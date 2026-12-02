"""Run the native-template smoke and paired TP1 deployments on Clariden."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = json.loads((HERE / "runtime.json").read_text())
MODEL = "apertus-8b-paired"
INNER = "<|inner_prefix|>"
OUTER = "<|inner_suffix|>"
MODES = ("off", "on")
PROBE = (
    "A shop buys 36 books for 9 francs each. It sells 28 books for 14 francs each "
    "and the rest for 7 francs each. What is its total profit in francs?"
)
ARMS = [("plain", 0), ("think-off", 3), ("think-on", 7), ("think-off", 7), ("think-on", 3)]


def write_json(path: Path, data: object) -> None:
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path: Path, digest: str) -> str:
    actual = sha256(path)
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}, expected {digest}")
    return actual


def prepare(campaign: Path) -> None:
    source = Path(RUNTIME["runtime_source"])
    if (
        subprocess.check_output(
            ["git", "-C", source / "repo", "rev-parse", "HEAD"], text=True
        ).strip()
        != RUNTIME["runtime_source_revision"]
    ):
        raise ValueError(f"unexpected source revision for {source}")
    campaign.mkdir(mode=0o700, parents=True, exist_ok=False)
    shutil.copy2(HERE / "runtime.json", campaign)
    overlay_mounts = []
    for name, digest in RUNTIME["runtime_overlays"].items():
        dest = campaign / "overlays" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "ov" / name, dest)
        verify_file(dest, digest)
        overlay_mounts.append(f'  "{dest}:/{name}",')
    patches = campaign / "patches"
    patches.mkdir()
    for name, digest in RUNTIME["runtime_patches"].items():
        shutil.copy2(source / "repo" / "serving" / "patches" / name, patches / name)
        verify_file(patches / name, digest)
    template = Path(RUNTIME["target"]) / "chat_template.jinja"
    shutil.copy2(template, campaign)
    verify_file(campaign / template.name, RUNTIME["target_files"][template.name])
    for arm, head in RUNTIME["heads"].items():
        dest = campaign / "heads" / arm
        dest.mkdir(parents=True)
        shutil.copy2(Path(head["path"]) / "config.json", dest)
        verify_file(dest / "config.json", head["files"]["config.json"])
    (campaign / "environment.toml").write_text(
        (HERE / "environment.toml")
        .read_text()
        .format(image=RUNTIME["image"], overlays="\n".join(overlay_mounts))
    )


def verify_runtime(campaign: Path, out: Path) -> dict:
    target = Path(RUNTIME["target"])
    revision = (target / ".revision").read_text().strip()
    if revision != RUNTIME["target_revision"]:
        raise ValueError(f"unexpected target revision: {revision}")
    expected = {
        Path(RUNTIME["image"]): RUNTIME["image_sha256"],
        **{target / name: digest for name, digest in RUNTIME["target_files"].items()},
        **{Path("/") / name: digest for name, digest in RUNTIME["runtime_overlays"].items()},
        **{
            campaign / "patches" / name: digest
            for name, digest in RUNTIME["runtime_patches"].items()
        },
        **{
            Path(head["path"]) / name: digest
            for head in RUNTIME["heads"].values()
            for name, digest in head["files"].items()
        },
    }
    with ThreadPoolExecutor(max_workers=6) as pool:
        actual = list(pool.map(lambda item: verify_file(*item), expected.items()))
    packages = {
        name: importlib.metadata.version(name)
        for name in ("vllm", "torch", "transformers", "httpx")
    }
    if packages["vllm"] != RUNTIME["vllm_version"]:
        raise ValueError(f"unexpected vLLM version: {packages['vllm']}")
    from apertus_bench.node_sweep import _dspark_sha256

    report = {
        "sha256": dict(zip(map(str, expected), actual, strict=True)),
        "checkpoint_sha256": {
            arm: _dspark_sha256(head["path"]) for arm, head in RUNTIME["heads"].items()
        },
        "target_revision": revision,
        "runtime_source_revision": RUNTIME["runtime_source_revision"],
        "campaign_revision": os.environ.get("CAMPAIGN_REVISION"),
        "packages": packages,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "node": socket.gethostname(),
    }
    write_json(out / "runtime-verified.json", report)
    return report


def gpu_for_block(block: int) -> dict[str, str]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name", "--format=csv,noheader"],
        text=True,
    )
    fields = ("index", "uuid", "bus_id", "name")
    gpus = [dict(zip(fields, line.split(", "), strict=True)) for line in output.splitlines()]
    if len(gpus) != 4 or any("GH200" not in gpu["name"] for gpu in gpus):
        raise RuntimeError(f"expected one four-GH200 node, got: {gpus}")
    return sorted(gpus, key=lambda gpu: int(gpu["index"]))[(block - 1) % len(gpus)]


def serve_command(arm: str, k: int, port: int) -> list[str]:
    argv = [
        "vllm", "serve", RUNTIME["target"], "--served-model-name", MODEL,
        "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
        "--tensor-parallel-size", "1", "--max-model-len", "32768",
        "--gpu-memory-utilization", "0.8", "--max-num-batched-tokens", "16384",
        "--max-num-seqs", "256", "--no-enable-prefix-caching",
        "--chat-template-content-format", "string", "--enable-auto-tool-choice",
        "--tool-call-parser", "apertus",
        "--compilation-config.pass_config.fuse_allreduce_rms", "false",
    ]  # fmt: skip
    if arm != "plain":
        argv += [
            "--speculative-config",
            json.dumps(
                {
                    "method": "dspark",
                    "model": RUNTIME["heads"][arm]["path"],
                    "num_speculative_tokens": k,
                }
            ),
        ]
    return argv


@contextmanager
def server(out: Path, gpu: dict[str, str], arm: str, k: int) -> Iterator[tuple[str, str]]:
    import httpx

    out.mkdir(mode=0o700, exist_ok=False)
    with socket.socket() as listen:
        listen.bind(("127.0.0.1", 0))
        port = listen.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    argv = serve_command(arm, k, port)
    cache = out.parent / "cache" / f"{arm}-k{k}"
    overrides = {
        "CUDA_VISIBLE_DEVICES": gpu["uuid"],
        "VLLM_CACHE_ROOT": str(cache / "vllm"),
        "FLASHINFER_WORKSPACE_BASE": str(cache / "flashinfer"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "VLLM_CONFIG_ROOT": str(cache / "config"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
    }
    for val in overrides.values():
        if val.startswith("/"):
            Path(val).mkdir(parents=True, exist_ok=True)
    identifier = f"{os.environ['SLURM_JOB_ID']}-{out.name}"
    receipt = {
        "deployment_id": identifier,
        "arm": arm,
        "k": k,
        "base_url": url,
        "command": argv,
        "shell_command": shlex.join(argv),
        "environment": overrides,
        "node": socket.gethostname(),
        "gpu": gpu,
    }
    write_json(out / "launch.json", receipt)
    start = time.monotonic()
    with (out / "server.log").open("x") as log:
        process = subprocess.Popen(
            argv,
            env={**os.environ, **overrides},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            with httpx.Client(timeout=5, trust_env=False) as client:
                while time.monotonic() - start < 1800 and process.poll() is None:
                    try:
                        response = client.get(url + "/v1/models")
                        if response.is_success and any(
                            m["id"] == MODEL for m in response.json()["data"]
                        ):
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(2)
                else:
                    raise RuntimeError(
                        f"server failed readiness ({process.poll()}): {out / 'server.log'}"
                    )
            write_json(out / "ready.json", {"startup_seconds": time.monotonic() - start})
            yield url, identifier
        finally:
            # The engine worker can outlive the API process after a failed startup.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            if process.returncode is not None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(RUNTIME["target"], local_files_only=True)


def mode_check(url: str, out: Path, arm: str, tok) -> None:
    import httpx

    from apertus_bench.prometheus import parse_speculative_snapshot

    renders = {}
    checks = {}
    with httpx.Client(timeout=180, trust_env=False) as client:
        for mode in MODES:
            payload = {
                "model": MODEL,
                "messages": [{"role": "user", "content": PROBE}],
                "chat_template_kwargs": {"enable_thinking": mode == "on"},
                "temperature": 0,
                "seed": 1,
                "max_tokens": 1024,
                "return_token_ids": True,
                "skip_special_tokens": False,
            }
            response = client.post(url + "/v1/chat/completions", json=payload)
            response.raise_for_status()
            result = response.json()
            write_json(out / f"mode-{mode}-raw.json", result)
            prompt = result["prompt_token_ids"]
            choice = result["choices"][0]
            tokens = choice["token_ids"]
            rendered = tok.decode(prompt, skip_special_tokens=False)
            completion = tok.decode(tokens, skip_special_tokens=False)
            renders[mode] = (prompt, rendered)
            expected = "enabled" if mode == "on" else "disabled"
            thought, marker, final = completion.partition(OUTER)
            reasoning = thought.partition(INNER)[2].strip()
            usage = result["usage"]
            checks[mode] = {
                "prompt_hash": hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                "template_mode": f"Deliberation: {expected}\n" in rendered,
                "completion_tokens": usage["completion_tokens"],
                "valid_usage": usage["prompt_tokens"] == len(prompt)
                and usage["completion_tokens"] > 0,
                "finish_reason": choice["finish_reason"],
                "reasoning_markers": bool(reasoning and marker),
                "has_final": bool(final.replace("<|assistant_end|>", "").strip())
                if marker
                else bool(completion.strip()),
                "has_inner_marker": INNER in completion,
            }
        metrics = client.get(url + "/metrics")
        metrics.raise_for_status()
    (out / "mode-metrics.prom").write_text(metrics.text)
    spec = parse_speculative_snapshot(metrics.text, MODEL)
    off, on = renders["off"], renders["on"]
    matched_render = (
        off[0] != on[0]
        and off[1].replace("Deliberation: disabled\n", "Deliberation: enabled\n", 1) == on[1]
    )
    passed = (
        matched_render
        and all(
            check["template_mode"]
            and check["valid_usage"]
            and check["has_final"]
            and check["finish_reason"] == "stop"
            for check in checks.values()
        )
        and checks["on"]["reasoning_markers"]
        and not checks["off"]["has_inner_marker"]
        and (
            spec.enabled and spec.drafts > 0 and spec.accepted_tokens > 0
            if arm != "plain"
            else spec.drafts == 0
        )
    )
    write_json(
        out / "mode-check.json",
        {
            "passed": passed,
            "difference_only_deliberation": matched_render,
            "modes": checks,
            "speculative_metrics": spec.to_dict(),
        },
    )
    if not passed:
        raise RuntimeError(
            f"native rendering or reasoning completion failed: {out / 'mode-check.json'}"
        )


def smoke(campaign: Path, out: Path) -> None:
    verify_runtime(campaign, out)
    tok = tokenizer()
    gpu = gpu_for_block(1)
    for arm, k in ARMS:
        deployment = out / f"{arm}-k{k}"
        print(f"smoke {arm} k={k} on {gpu['uuid']}", flush=True)
        with server(deployment, gpu, arm, k) as (url, _):
            mode_check(url, deployment, arm, tok)
    write_json(out / "smoke.json", {"passed": True, "gpu": gpu, "arms": ARMS})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=lambda path: Path(path).resolve())
    parser.add_argument("out", type=lambda path: Path(path).resolve())
    parser.add_argument("stage", choices=("prepare", "smoke"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.campaign)
    else:
        smoke(args.campaign, args.out)


if __name__ == "__main__":
    main()
