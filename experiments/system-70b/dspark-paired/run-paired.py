"""Run the paired 70B TP4 campaign inside the pinned Clariden container."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx

from apertus_bench.node_sweep import _stop, _wait_ready, build_plan
from apertus_bench.task_speed import controlled_spec

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RUNTIME = SimpleNamespace(**runpy.run_path(str(HERE.parent / "dspark-kgrid/run-block.py")))
TARGET = Path(RUNTIME.TARGET)
NATIVE_TEMPLATE = TARGET / "chat_template.jinja"
GPU_IDS = "0,1,2,3"
MODES = ("off", "on")
INNER_PREFIX = "<|inner_prefix|>"
INNER_SUFFIX = "<|inner_suffix|>"
SMOKE_MESSAGES = [
    {
        "role": "user",
        "content": (
            "Compute 17 multiplied by 23. Work it out, then state the final answer clearly."
        ),
    },
]


def prepare(root: Path, preflight: Path) -> None:
    root.mkdir(parents=True)
    shutil.copy2(preflight, root / "preflight.json")
    for name, digest in RUNTIME.OVERLAYS.items():
        path = root / "overlays" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(RUNTIME.PILOT) / "overlays" / name, path)
        if RUNTIME.sha256(path) != digest:
            raise ValueError(f"pinned overlay mismatch: {name}")
    drafter = root / "drafter"
    drafter.mkdir()
    for name in RUNTIME.DRAFTER_SMALL_FILES:
        shutil.copy2(Path(RUNTIME.DRAFTER) / name, drafter / name)
    if RUNTIME.sha256(drafter / "config.json") != RUNTIME.DRAFTER_FILES["config.json"]:
        raise ValueError("pinned drafter config mismatch")
    if not verify_pins(root, mounted=False)["passed"]:
        raise ValueError("preflight identity mismatch")
    shutil.copy2(NATIVE_TEMPLATE, root / "chat_template.jinja")
    mounts = "\n".join(f'  "{root / "overlays" / name}:/{name}",' for name in RUNTIME.OVERLAYS)
    (root / "environment.toml").write_text(
        RUNTIME.ENVIRONMENT.format(image=RUNTIME.IMAGE, overlays=mounts)
    )


def verify_pins(root: Path, *, mounted: bool) -> dict[str, Any]:
    preflight = json.loads((root / "preflight.json").read_text())
    expected = {
        RUNTIME.IMAGE: RUNTIME.IMAGE_SHA256,
        **{
            str(Path(RUNTIME.DRAFTER) / name): digest
            for name, digest in RUNTIME.DRAFTER_FILES.items()
        },
    }
    files = preflight["files"]
    overlays = RUNTIME.mounted_overlays() if mounted else {}
    checks = {
        "preflight_passed": preflight["passed"],
        "expected_pins": all(files.get(path) == digest for path, digest in expected.items()),
        "target_files": set(files) == {str(path) for path in RUNTIME.runtime_files()},
        "target_revision": (
            preflight["target_revision_file"] == (TARGET / ".revision").read_text().strip()
            == RUNTIME.TARGET_REVISION
        ),
        "native_template": RUNTIME.sha256(NATIVE_TEMPLATE) == files[str(NATIVE_TEMPLATE)],
        "overlays": all(item["actual"] == item["expected"] for item in overlays.values()),
    }
    return {"passed": all(checks.values()), "checks": checks, "mounted_overlays": overlays}


def server_configs() -> dict[int, Any]:
    # Same k-grid engine flags, without the production chat-template override.
    suite = {"name": "dspark-paired", "generation": {}, "slices": [], "concurrencies": []}
    spec = controlled_spec(suite, Path("/dev/null"), str(TARGET), RUNTIME.DRAFTER, "", ks=[3, 7])
    spec["stage"] = "70b"
    arms = spec["arms"]
    for arm in arms:
        arm.update(
            tensor_parallel_size=RUNTIME.TP,
            vllm_args=["--dtype", "bfloat16", "--no-enable-log-requests"],
        )
    return dict(zip((0, 3, 7), build_plan(spec, check_heads=False).arms, strict=True))


async def smoke(base: str, model: str, out: Path) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TARGET, local_files_only=True)
    native_template_content = NATIVE_TEMPLATE.read_text()
    prefix = tokenizer.convert_tokens_to_ids(INNER_PREFIX)
    suffix = tokenizer.convert_tokens_to_ids(INNER_SUFFIX)
    if prefix == suffix or tokenizer.unk_token_id in {prefix, suffix}:
        raise ValueError("tokenizer cannot resolve Apertus reasoning delimiter IDs")
    records = {}
    async with httpx.AsyncClient(timeout=600) as client:
        for mode in MODES:
            kwargs = {"enable_thinking": mode == "on"}
            native = tokenizer.apply_chat_template(
                SMOKE_MESSAGES, chat_template=native_template_content, tokenize=False,
                add_generation_prompt=True, **kwargs,
            )
            expected = tokenizer.encode(native, add_special_tokens=False)
            common = {
                "model": model,
                "messages": SMOKE_MESSAGES,
                "chat_template_kwargs": kwargs,
                "add_generation_prompt": True,
            }
            rendered = await client.post(base + "/tokenize", json=common)
            rendered.raise_for_status()
            served = rendered.json()["tokens"]
            completion = await client.post(
                base + "/v1/chat/completions",
                json={
                    **common,
                    "return_token_ids": True,
                    "skip_special_tokens": False,
                    "temperature": 0,
                    "top_p": 1,
                    "seed": 1,
                    "max_tokens": 512,
                },
            )
            completion.raise_for_status()
            data = completion.json()
            choice = data["choices"][0]
            ids = choice["token_ids"]
            parsed = choice["message"]
            decoded = tokenizer.decode(ids, skip_special_tokens=False)
            if mode == "on" and prefix in ids and suffix in ids:
                start, end = ids.index(prefix), ids.index(suffix)
                reasoning = tokenizer.decode(ids[start + 1 : end], skip_special_tokens=True)
                final = tokenizer.decode(ids[end + 1 :], skip_special_tokens=True)
            else:
                reasoning = parsed.get("reasoning") or parsed.get("reasoning_content") or ""
                final = tokenizer.decode(ids, skip_special_tokens=True)
            prompt_ids = data.get("prompt_token_ids", choice.get("prompt_token_ids"))
            usage = data["usage"]
            checks = {
                "native_deliberation": (
                    f"Deliberation: {'enabled' if mode == 'on' else 'disabled'}\n" in native
                ),
                "render_equals_native": served == expected,
                "completion_prompt_matches": prompt_ids in (None, served),
                "exact_usage": (
                    usage["prompt_tokens"] == len(served) and usage["completion_tokens"] == len(ids)
                ),
                "natural_finish": choice["finish_reason"] == "stop",
                "reasoning_mode": (
                    bool(reasoning.strip())
                    if mode == "on"
                    else prefix not in ids and suffix not in ids and not reasoning
                ),
                "final_answer": bool(re.search(r"\b391\b", final)),
            }
            records[mode] = {
                "checks": checks,
                "native": native,
                "native_token_ids": expected,
                "server_token_ids": served,
                "completion": data,
                "decoded": decoded,
                "reasoning": reasoning,
                "final": final,
            }
    checks = {
        "different_tokens": records["off"]["server_token_ids"] != records["on"]["server_token_ids"],
        **{mode: all(records[mode]["checks"].values()) for mode in MODES},
    }
    RUNTIME.write_json(out / "native-smoke.json", {"checks": checks, "modes": records})
    if not all(checks.values()):
        detail = {mode: records[mode]["checks"] for mode in MODES}
        raise RuntimeError(f"native reasoning smoke failed: {detail}, {checks}")


async def serve(args: argparse.Namespace, k: int, name: str, out: Path) -> dict[str, Any]:
    arm = server_configs()[k]
    out.mkdir()
    argv = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server", *arm.serve_argv[2:],
        "--port", str(arm.port),
    ]
    env = {
        "CUDA_VISIBLE_DEVICES": GPU_IDS,
        "VLLM_CACHE_ROOT": str(Path(os.environ["SWEEP_CACHE_ROOT"]) / arm.name),
    }
    key = f"paired70b-{os.environ['SLURM_JOB_ID']}-{name}"
    status = {
        "deployment_id": key,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "node": os.environ["SLURMD_NODENAME"],
        "argv": argv,
        "environment": env,
        "model": arm.served_model,
        "k": k,
        "state": "starting",
    }
    status_path = out / "status.json"
    RUNTIME.write_json(status_path, status)
    started = time.monotonic()
    with (out / "replica.out").open("wb") as log:
        process = await asyncio.create_subprocess_exec(
            *argv, stdout=log, stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, **env}, start_new_session=True,
        )
        try:
            status["ready_seconds"] = await _wait_ready(
                name, arm.port, arm.served_model, [process], 2400,
            )
            status["state"] = "ready"
            RUNTIME.write_json(status_path, status)
            base = f"http://127.0.0.1:{arm.port}"
            await smoke(base, arm.served_model, out)
            status["state"] = "completed"
        except Exception as exc:
            status["state"] = "failed"
            status["error"] = str(exc)
            raise
        finally:
            await _stop(process)
            status["elapsed_seconds"] = time.monotonic() - started
            RUNTIME.write_json(status_path, status)
    return status


async def run(args: argparse.Namespace) -> None:
    root, out = args.campaign, args.output
    out.mkdir()
    provenance = {
        "source_revision": (REPO / "REVISION").read_text().strip(),
        "source_branch": (REPO / "SOURCE_BRANCH").read_text().strip(),
        "argv": sys.argv,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "node": os.environ["SLURMD_NODENAME"],
        "target_model": str(TARGET),
        "target_revision": RUNTIME.TARGET_REVISION,
        "target_tensor_parallel_size": RUNTIME.TP,
        "image": RUNTIME.IMAGE,
        "image_sha256": RUNTIME.IMAGE_SHA256,
        "checkpoint_sha256": RUNTIME.DRAFTER_CHECKPOINT_SHA256,
        "chat_template_sha256": RUNTIME.sha256(NATIVE_TEMPLATE),
        "drafter_provenance": RUNTIME.DRAFTER_PROVENANCE,
        "physical_gpu": GPU_IDS,
        "gpu_inventory": subprocess.check_output(
            [
                "nvidia-smi", "--query-gpu=index,uuid,name,memory.total,clocks.max.sm,power.limit",
                "--format=csv",
            ],
            text=True,
        ),
        "pinned_runtime": verify_pins(root, mounted=True),
    }
    RUNTIME.write_json(out / "provenance.json", provenance)
    if not provenance["pinned_runtime"]["passed"]:
        raise RuntimeError("pinned runtime verification failed")
    stages = [(0, "plain"), (3, "think-off-k3")]
    for k, name in stages:
        print(f"starting {name} on {provenance['node']}", flush=True)
        await serve(args, k, name, out / name)
        print(f"native smoke passed {name}", flush=True)
    recheck = RUNTIME.recheck_runtime(root, out)
    RUNTIME.artifact_manifest(out)
    if not recheck["passed"]:
        raise RuntimeError("pinned runtime recheck failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--campaign", required=True, type=lambda p: Path(p).resolve())
    prep.add_argument("--preflight", required=True, type=Path)
    job = commands.add_parser("smoke")
    job.add_argument("--campaign", required=True, type=lambda p: Path(p).resolve())
    job.add_argument("--output", required=True, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.campaign, args.preflight)
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
