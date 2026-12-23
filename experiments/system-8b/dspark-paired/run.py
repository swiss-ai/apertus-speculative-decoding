"""Run the native-template smoke and paired TP1 deployments on Clariden."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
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
PROBE = "Compute 17 multiplied by 23. Work it out, then state the final answer clearly."
PROBE_CAP = 4096
ARMS = [("plain", 0), ("think-off", 3), ("think-on", 7), ("think-off", 7), ("think-on", 3)]
CORPUS_SHA256 = "31d85972fe923b464c846ecc8ca01ee7d3722e9adcd9de8a1ba6a10a50809e0b"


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
    module = importlib.util.find_spec("vllm")
    if module is None or not (module.origin or "").startswith("/workspace/vllm/vllm/"):
        raise ValueError(f"vLLM must import from the overlaid container source: {module}")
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
        "vllm_origin": module.origin,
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


def gpu_memory_used(gpu: str) -> int:
    return int(
        subprocess.check_output(
            ["nvidia-smi", "--id", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
    )


def check_teardown(out: Path, gpu: str, initial_mib: int) -> None:
    started = time.monotonic()
    samples = []
    idle = 0
    while time.monotonic() - started < 120:
        used = gpu_memory_used(gpu)
        samples.append({"seconds": time.monotonic() - started, "mib": used})
        idle = idle + 1 if used <= initial_mib + 64 else 0
        if idle == 2:
            break
        time.sleep(2)
    write_json(
        out / "teardown.json",
        {
            "gpu": gpu,
            "passed": idle == 2,
            "initial_mib": initial_mib,
            "allowance_mib": 64,
            "samples": samples,
        },
    )
    if idle != 2:
        raise RuntimeError(
            f"GPU retained allocations after server teardown: {out / 'teardown.json'}"
        )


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
def server(
    out: Path, gpu: dict[str, str], arm: str, k: int, *, extra: tuple[str, ...] = ()
) -> Iterator[tuple[str, str]]:
    import httpx

    out.mkdir(mode=0o700, exist_ok=False)
    with socket.socket() as listen:
        listen.bind(("127.0.0.1", 0))
        port = listen.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    argv = [*serve_command(arm, k, port), *extra]
    cache = out.parent / "cache" / out.name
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
    initial_gpu_mib = gpu_memory_used(gpu["uuid"])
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
            # The API can finish before a worker in its process group frees GPU memory.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            check_teardown(out, gpu["uuid"], initial_gpu_mib)


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(RUNTIME["target"], local_files_only=True)


def mode_check(url: str, out: Path, arm: str, tok) -> None:
    import httpx

    from apertus_bench.prometheus import parse_speculative_snapshot

    renders = {}
    checks = {}
    template = (Path(RUNTIME["target"]) / "chat_template.jinja").read_text()
    messages = [{"role": "user", "content": PROBE}]
    inner = tok.convert_tokens_to_ids(INNER)
    outer = tok.convert_tokens_to_ids(OUTER)
    if inner == outer or tok.unk_token_id in {inner, outer}:
        raise ValueError("pinned tokenizer does not recognize the native reasoning delimiters")
    with httpx.Client(timeout=600, trust_env=False) as client:
        for mode in MODES:
            template_kwargs = {"enable_thinking": mode == "on"}
            common = {
                "model": MODEL,
                "messages": messages,
                "chat_template_kwargs": template_kwargs,
                "add_generation_prompt": True,
            }
            native = tok.apply_chat_template(
                messages,
                chat_template=template,
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )
            expected_tokens = tok.encode(native, add_special_tokens=False)
            rendered = client.post(url + "/tokenize", json=common)
            rendered.raise_for_status()
            served_render = rendered.json()
            write_json(out / f"mode-{mode}-render-raw.json", served_render)
            payload = {
                **common,
                "temperature": 0,
                "top_p": 1,
                "seed": 1,
                "max_tokens": PROBE_CAP,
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
            rendered_text = tok.decode(prompt, skip_special_tokens=False)
            renders[mode] = (prompt, rendered_text)
            expected = "enabled" if mode == "on" else "disabled"
            reasoning = ""
            final = tok.decode(tokens, skip_special_tokens=True)
            if inner in tokens and outer in tokens:
                start, end = tokens.index(inner), tokens.index(outer)
                reasoning = tok.decode(tokens[start + 1 : end], skip_special_tokens=True).strip()
                final = tok.decode(tokens[end + 1 :], skip_special_tokens=True)
            usage = result["usage"]
            checks[mode] = {
                "prompt_hash": hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                "template_mode": f"Deliberation: {expected}\n" in rendered_text,
                "render_matches_native": served_render["tokens"] == prompt == expected_tokens,
                "completion_tokens": usage["completion_tokens"],
                "valid_usage": usage["prompt_tokens"] == len(prompt)
                and usage["completion_tokens"] == len(tokens) > 0,
                "finish_reason": choice["finish_reason"],
                "reasoning_markers": bool(reasoning),
                "has_final": bool(re.search(r"\b391\b", final)),
                "has_inner_marker": inner in tokens or outer in tokens,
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
            and check["render_matches_native"]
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


async def stream_check(url: str, out: Path) -> None:
    from apertus_bench.client import StreamingChatClient
    from apertus_bench.workloads import Prompt

    results = []
    async with StreamingChatClient(url, MODEL, None, timeout_seconds=600) as client:
        for mode in MODES:
            prompt = Prompt(
                f"native-stream-{mode}",
                "gsm8k",
                [{"role": "user", "content": PROBE}],
                PROBE_CAP,
                {"enable_thinking": mode == "on"},
            )
            measurement = await client.request(
                prompt, 0, temperature=0.7, top_p=0.8, top_k=20, seed=11,
                max_tokens=PROBE_CAP, ignore_eos=False, store_output=True,
                skip_special_tokens=False,
            )  # fmt: skip
            text = measurement.reasoning_output or measurement.output or ""
            results.append(
                {
                    "mode": mode,
                    "passed": measurement.success and bool(measurement.completion_tokens),
                    "has_reasoning": bool(measurement.reasoning_output)
                    or (INNER in text and OUTER in text),
                    "completion_tokens": measurement.completion_tokens,
                    "finish_reason": measurement.finish_reason,
                }
            )
            write_json(out / f"stream-{mode}-raw.json", measurement.to_dict())
    write_json(out / "stream-check.json", results)
    if not all(result["passed"] for result in results):
        raise RuntimeError(f"sampled streaming probe failed: {out / 'stream-check.json'}")


def capture(url: str, deployment_id: str, out: Path, prompts: list, modes: tuple, tok) -> dict:
    import httpx

    records = {}
    capture_dir = out / "correctness-raw"
    capture_dir.mkdir(mode=0o700)
    with httpx.Client(timeout=180, trust_env=False) as client:
        for mode in modes:
            repeats = []
            for repeat in (1, 2):
                cases = []
                for index, prompt in enumerate(prompts):
                    response = client.post(
                        url + "/v1/chat/completions",
                        json={
                            "model": MODEL,
                            "messages": prompt.messages,
                            "chat_template_kwargs": {"enable_thinking": mode == "on"},
                            "temperature": 0,
                            "top_p": 1,
                            "seed": 1 + index,
                            "max_tokens": 384,
                            "return_token_ids": True,
                            "skip_special_tokens": False,
                        },
                    )
                    raw = response.json() if response.is_success else {"body": response.text}
                    choice = (raw.get("choices") or [{}])[0]
                    tokens = choice.get("token_ids")
                    output = tok.decode(tokens, skip_special_tokens=False) if tokens else ""
                    usage = raw.get("usage") or {}
                    cases.append(
                        {
                            "prompt_id": prompt.id,
                            "workload": prompt.workload,
                            "response": raw,
                            "measurement": {
                                "success": bool(
                                    response.is_success
                                    and output
                                    and usage.get("prompt_tokens")
                                    and usage.get("completion_tokens")
                                    and choice.get("finish_reason") in ("stop", "length")
                                ),
                                "completion_tokens": usage.get("completion_tokens"),
                                "finish_reason": choice.get("finish_reason"),
                                "output": output,
                                "output_sha256": hashlib.sha256(output.encode()).hexdigest(),
                            },
                        }
                    )
                record = {
                    "model": MODEL,
                    "base_url": url,
                    "deployment_id": deployment_id,
                    "sampling": {"temperature": 0, "top_p": 1, "seed": 1, "mode": mode},
                    "cases": cases,
                }
                write_json(capture_dir / f"{mode}-{repeat}.json", record)
                repeats.append(record)
            records[mode] = repeats
    return records


def correctness(captured: dict, block: int, partition: int, modes_to_check=MODES) -> dict:
    from apertus_bench.correctness import calibrate_gate, compare_captures

    plain = captured[("plain", 0)]
    restart = captured[("plain-restart", 0)]
    controls = {}
    for mode in modes_to_check:
        original, relaunched = plain[mode], restart[mode]
        controls[mode] = [
            compare_captures(*original),
            compare_captures(*relaunched),
            *(compare_captures(a, b) for a in original for b in relaunched),
        ]
    rows = []
    for (arm, k), modes in captured.items():
        if arm.startswith("plain"):
            continue
        for mode, repeats in modes.items():
            repeated = compare_captures(*repeats)
            control_ok = all(
                row["comparable_cases"] == row["total_cases"] for row in controls[mode]
            )
            comparisons = [
                calibrate_gate(compare_captures(a, b), controls[mode])
                for a, b in zip(plain[mode], repeats, strict=True)
            ]
            rows.append(
                {
                    "block": block,
                    "partition": partition,
                    "arm": arm,
                    "k": k,
                    "mode": mode,
                    "passed": control_ok and all(row["passed"] for row in comparisons),
                    "deployment_id": repeats[0]["deployment_id"],
                    "plain_deployment_id": plain[mode][0]["deployment_id"],
                    "plain_restart_deployment_id": restart[mode][0]["deployment_id"],
                    "within_deployment": repeated,
                    "plain_control_succeeded": control_ok,
                    "comparisons": comparisons,
                }
            )
    return {"gates": rows, "plain_controls": controls}


def benchmark(campaign: Path, out: Path, args: argparse.Namespace) -> None:
    from apertus_bench.dspark_paired import SLICES, load_corpus, matrix

    manifest, prompts, _ = load_corpus(args.corpus)
    if manifest["corpus_sha256"] != CORPUS_SHA256:
        raise ValueError("campaign corpus does not match its frozen digest")
    selection = json.loads(args.selection.read_text()) if args.selection else None
    deployments = matrix("8b", args.stage, args.block, selection, args.partition, args.partitions)
    write_json(out / "matrix.json", deployments)
    runtime = verify_runtime(campaign, out)
    tok = tokenizer()
    gpu = gpu_for_block(args.block)
    correctness_prompts = [prompts[label][0] for label in SLICES]
    modes = MODES if (args.block + args.partition) % 2 == 0 else MODES[::-1]
    captured = {}
    outcomes = []
    restart = out / "plain-restart-k0"
    with server(restart, gpu, "plain", 0) as (url, identifier):
        mode_check(url, restart, "plain", tok)
        captured[("plain-restart", 0)] = capture(
            url, identifier, restart, correctness_prompts, modes, tok
        )
    for entry in deployments:
        arm, k = entry["arm"], entry["k"]
        deployment = out / f"{arm}-k{k}"
        print(f"{args.stage} block={args.block} partition={args.partition} {arm} k={k}", flush=True)
        with server(deployment, gpu, arm, k) as (url, identifier):
            mode_check(url, deployment, arm, tok)
            asyncio.run(stream_check(url, deployment))
            captured[(arm, k)] = capture(
                url, identifier, deployment, correctness_prompts, modes, tok
            )
            metadata = {
                "target_model": RUNTIME["target_model"],
                "target_revision": RUNTIME["target_revision"],
                "target_tensor_parallel_size": "1",
                "node": runtime["node"],
                "physical_gpu": gpu["uuid"],
                "gpu_index": gpu["index"],
                "slurm_job_id": runtime["slurm_job_id"],
                "deployment_id": identifier,
                "container_image": RUNTIME["image"],
                "container_image_sha256": RUNTIME["image_sha256"],
                "native_reasoning_parser": "false",
            }
            if arm != "plain":
                metadata["checkpoint_sha256"] = runtime["checkpoint_sha256"][arm]
            argv = [
                sys.executable, "-m", "apertus_bench.dspark_paired", "run",
                "--size", "8b", "--stage", args.stage, "--block", str(args.block),
                "--partition", str(args.partition), "--partitions", str(args.partitions),
                "--arm", arm, "--k", str(k), "--corpus", str(args.corpus),
                "--base-url", url, "--model", MODEL, "--out", str(deployment),
            ]  # fmt: skip
            if args.selection:
                argv += ["--selection", str(args.selection)]
            for key, value in metadata.items():
                argv += ["--metadata", f"{key}={value}"]
            timing = subprocess.run(argv, cwd=HERE.parents[2], check=False)
            outcomes.append({"deployment_id": identifier, "timing_exit_code": timing.returncode})
    write_json(out / "correctness.json", correctness(captured, args.block, args.partition))
    complete = all(outcome["timing_exit_code"] == 0 for outcome in outcomes)
    write_json(out / "block-status.json", {"complete": complete, "outcomes": outcomes})
    if not complete:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=lambda path: Path(path).resolve())
    parser.add_argument("out", type=lambda path: Path(path).resolve())
    parser.add_argument("stage", choices=("prepare", "smoke", "screen", "confirm"))
    parser.add_argument("--block", type=int, default=1)
    parser.add_argument("--partition", type=int, default=1)
    parser.add_argument("--partitions", type=int, default=1)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.campaign)
    elif args.stage == "smoke":
        smoke(args.campaign, args.out)
    else:
        if args.corpus is None:
            parser.error("measurement stages require --corpus")
        benchmark(args.campaign, args.out, args)


if __name__ == "__main__":
    main()
