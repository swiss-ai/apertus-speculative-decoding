"""Run the paired 70B TP4 campaign inside the pinned Clariden container."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import runpy
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import dataclass, replace
from importlib.metadata import version
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import yaml

from apertus_bench.client import StreamingChatClient
from apertus_bench.correctness import (
    GateTolerance,
    capture_greedy_outputs,
    compare_capture_files,
    run_correctness_gate,
)
from apertus_bench.dspark_paired import MATCHED_HEADS, load_corpus, matrix, write_json
from apertus_bench.dspark_paired_training import freeze_exports
from apertus_bench.eagle import checkpoint_manifest_sha256
from apertus_bench.node_sweep import _stop, _wait_ready, build_plan
from apertus_bench.task_speed import controlled_spec
from apertus_bench.workloads import load_prompts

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
CORRECTNESS_PROMPTS = REPO / "workloads/smoke.jsonl"
CORRECTNESS_PROTOCOL = REPO / "experiments/smoke-70b/experiment.yaml"


@dataclass(frozen=True)
class Deployment:
    arm: str
    k: int
    cells: tuple[dict[str, Any], ...] = ()

    @property
    def name(self) -> str:
        return f"{self.arm}-k{self.k}" if self.k else self.arm


def candidate_heads(manifest: Path, *, verify: bool) -> dict[str, dict]:
    reports = json.loads(manifest.read_text())
    if set(reports) != set(MATCHED_HEADS) - {"think-off"}:
        raise ValueError("expected the on-only and mixed exported heads")
    parent = Path(reports["on-only"]["path"]).parent
    if reports != freeze_exports(parent, RUNTIME.TARGET_REVISION):
        raise ValueError("candidate identities or training receipts differ from frozen exports")
    seen = {RUNTIME.DRAFTER_CHECKPOINT_SHA256}
    for arm, record in reports.items():
        path = Path(record["path"])
        digest = record["checkpoint_sha256"]
        if not path.is_absolute() or not re.fullmatch(r"[a-f0-9]{64}", digest) or digest in seen:
            raise ValueError(f"invalid or duplicate head identity for {arm}")
        seen.add(digest)
        if verify:
            weights = sorted(path.glob("*.safetensors"))
            if not weights or checkpoint_manifest_sha256(path, weights) != digest:
                raise ValueError(f"{arm} weights or configuration differ from the frozen export")
    return reports


def prepare(args: argparse.Namespace) -> None:
    root = args.campaign
    if args.candidate_heads:
        candidate_heads(args.candidate_heads, verify=False)
        if not args.corpus:
            raise ValueError("matched heads require the frozen corpus")
    proof = check_smoke(args.native_smoke) if args.native_smoke else None
    if args.corpus:
        load_corpus(args.corpus)
        if not proof:
            raise ValueError("a passing native smoke is required to prepare a timed campaign")
    root.mkdir(parents=True, mode=0o700)
    shutil.copy2(args.preflight, root / "preflight.json")
    if args.candidate_heads:
        shutil.copy2(args.candidate_heads, root / "candidate-heads.json")
        for arm, entry in candidate_heads(args.candidate_heads, verify=False).items():
            archive = root / "training" / arm
            archive.mkdir(parents=True)
            shutil.copy2(Path(entry["path"]) / "training-receipt.json", archive)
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
    if args.corpus:
        shutil.copytree(args.corpus, root / "corpus")
        shutil.copy2(CORRECTNESS_PROMPTS, root / "correctness-prompts.jsonl")
        shutil.copy2(CORRECTNESS_PROTOCOL, root / "correctness-protocol.yaml")
        RUNTIME.write_json(root / "admitted-smoke.json", proof)


def check_smoke(path: Path) -> dict[str, Any]:
    recheck = json.loads((path / "runtime-recheck.json").read_text())
    proof = {}
    for name in ("plain", "think-off-k3"):
        report = json.loads((path / name / "native-smoke.json").read_text())
        status = json.loads((path / name / "status.json").read_text())
        drain = json.loads((path / name / "cleanup.json").read_text())
        if (
            status["state"] != "completed"
            or not all(report["checks"].values())
            or not drain["drained"]
        ):
            raise ValueError(f"{name} has no passing native smoke")
        proof[name] = {
            "deployment_id": status["deployment_id"], "checks": report["checks"],
            "gpu_memory_drained": True,
        }
    if not recheck["passed"]:
        raise ValueError("native smoke runtime recheck failed")
    return {"path": str(path), "deployments": proof, "runtime_recheck": recheck["passed"]}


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


def server_configs(drafter: str = RUNTIME.DRAFTER) -> dict[int, Any]:
    # Same k-grid engine flags, without the production chat-template override.
    suite = {"name": "dspark-paired", "generation": {}, "slices": [], "concurrencies": []}
    spec = controlled_spec(suite, Path("/dev/null"), str(TARGET), drafter, "", ks=[3, 7])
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
                    "max_tokens": 2048,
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


async def capture(base: str, model: str, key: str, root: Path, out: Path) -> float:
    started = time.monotonic()
    prompts = load_prompts(root / "correctness-prompts.jsonl")
    async with StreamingChatClient(base, model, None, timeout_seconds=600.0) as client:
        for mode in MODES:
            cases = [
                replace(prompt, chat_template_kwargs={"enable_thinking": mode == "on"})
                for prompt in prompts
            ]
            for number in (1, 2):
                path = out / "correctness" / mode / f"capture-{number}.json"
                result = await capture_greedy_outputs(
                    client, cases, path, max_tokens=None, seed=1, deployment_id=key,
                )
                if not all(case["measurement"]["success"] for case in result["cases"]):
                    raise RuntimeError(f"failed greedy capture: mode={mode} repeat={number}")
    return time.monotonic() - started


async def time_deployment(
    args: argparse.Namespace,
    deployment: Deployment,
    base: str,
    model: str,
    metadata: dict[str, str],
    out: Path,
) -> int:
    command = [
        sys.executable, "-m", "apertus_bench.dspark_paired", "run", "--size", "70b",
        "--stage", args.command, "--block", str(args.block), "--partition", str(args.partition),
        "--partitions", str(args.partitions), "--arm", deployment.arm, "--k", str(deployment.k),
        "--corpus", str(args.campaign / "corpus"), "--base-url", base, "--model", model,
        "--out", str(out),
    ]
    if args.selection:
        command.extend(["--selection", str(args.selection)])
    for name, value in metadata.items():
        command.extend(["--metadata", f"{name}={value}"])
    RUNTIME.write_json(out / "client-command.json", command)
    with (out / "timing.log").open("wb") as log:
        client = await asyncio.create_subprocess_exec(
            *command, stdout=log, stderr=asyncio.subprocess.STDOUT,
        )
        try:
            return await client.wait()
        finally:
            if client.returncode is None:
                client.terminate()
                await client.wait()


def gpu_memory() -> list[int]:
    command = [
        "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
    ]
    output = subprocess.check_output(command, text=True, timeout=15)
    return [int(line) for line in output.splitlines()]


def process_start(pid: int) -> str:
    stat = Path(f"/proc/{pid}/stat").read_text()
    # The process name can contain spaces and parentheses. Field 22 is start time.
    return stat.rpartition(")")[2].split()[19]


def process_identities(pid: int) -> dict[int, str]:
    listing = subprocess.check_output(["ps", "-eo", "pid=,ppid=,sid="], text=True, timeout=10)
    tasks = [tuple(map(int, line.split())) for line in listing.splitlines()]
    owned = {proc for proc, _, session in tasks if session == pid} | {pid}
    while related := {proc for proc, parent, _ in tasks if parent in owned} - owned:
        owned.update(related)
    identities = {}
    for proc in owned:
        with suppress(FileNotFoundError, ProcessLookupError):
            identities[proc] = process_start(proc)
    return identities


async def wait_for_gpu_drain(baseline: list[int], timeout: float) -> tuple[list[int], bool]:
    start = time.monotonic()
    while True:
        memory = gpu_memory()
        if all(used <= before + 512 for used, before in zip(memory, baseline, strict=True)):
            return memory, True
        if time.monotonic() - start >= timeout:
            return memory, False
        await asyncio.sleep(2)


async def stop_and_drain(
    process: asyncio.subprocess.Process, baseline: list[int], out: Path,
) -> None:
    started = time.monotonic()
    identities = process_identities(process.pid)
    forced = []
    await _stop(process)
    memory, drained = await wait_for_gpu_drain(baseline, 15)
    if not drained:
        # The API server can exit while TP workers keep the GPU allocation.
        # Check each original process's start time to reject reused PIDs.
        for pid, started_at in identities.items():
            with suppress(FileNotFoundError, ProcessLookupError):
                if process_start(pid) == started_at:
                    os.kill(pid, signal.SIGKILL)
                    forced.append(pid)
        memory, drained = await wait_for_gpu_drain(baseline, 60)
    RUNTIME.write_json(
        out / "cleanup.json",
        {
            "tracked_pids": sorted(identities),
            "forced_pids": sorted(forced),
            "baseline_mib": baseline,
            "final_mib": memory,
            "drained": drained,
            "elapsed_seconds": time.monotonic() - started,
        },
    )
    if not drained:
        raise RuntimeError(f"GPU memory failed to return near startup levels: {memory}")


async def serve(
    args: argparse.Namespace,
    deployment: Deployment,
    out: Path,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    name, k = deployment.name, deployment.k
    head = provenance.get("candidate_heads", {}).get(deployment.arm)
    arm = server_configs(head["path"] if head else RUNTIME.DRAFTER)[k]
    out.mkdir()
    argv = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server", *arm.serve_argv[2:],
        "--port", str(arm.port),
    ]
    env = {
        "CUDA_VISIBLE_DEVICES": GPU_IDS,
        "VLLM_CACHE_ROOT": str(Path(os.environ["SWEEP_CACHE_ROOT"]) / arm.name),
    }
    key = f"paired70b-{provenance['slurm_job_id']}-{name}"
    status = {
        "deployment_id": key,
        "slurm_job_id": provenance["slurm_job_id"],
        "node": provenance["node"],
        "argv": argv,
        "environment": env,
        "model": arm.served_model,
        "k": k,
        "state": "starting",
    }
    if k:
        status["checkpoint_sha256"] = (
            head["checkpoint_sha256"] if head else RUNTIME.DRAFTER_CHECKPOINT_SHA256
        )
    status_path = out / "status.json"
    RUNTIME.write_json(status_path, status)
    started = time.monotonic()
    baseline = gpu_memory()
    if len(baseline) != RUNTIME.TP or any(used > 1024 for used in baseline):
        raise RuntimeError(f"allocation GPUs are not idle at startup: {baseline}")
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
            print(f"native smoke passed {name}", flush=True)
            if args.command != "smoke":
                status["capture_seconds"] = await capture(
                    base, arm.served_model, key, args.campaign, out,
                )
                RUNTIME.write_json(status_path, status)
            if deployment.cells:
                metadata = {
                    name: str(provenance[name])
                    for name in (
                        "target_model", "target_revision", "target_tensor_parallel_size",
                        "node", "physical_gpu", "slurm_job_id", "image", "image_sha256",
                        "source_revision", "source_branch", "chat_template_sha256",
                        "shared_source_revision",
                    )
                }
                if k:
                    metadata["checkpoint_sha256"] = status["checkpoint_sha256"]
                    metadata["drafter_path"] = head["path"] if head else RUNTIME.DRAFTER
                if args.command == "matched":
                    metadata["candidate_heads_sha256"] = provenance["candidate_heads_sha256"]
                metadata["deployment_id"] = key
                status["timing_exit_code"] = await time_deployment(
                    args, deployment, base, arm.served_model, metadata, out,
                )
                if process.returncode is not None:
                    raise RuntimeError(f"server exited during timing: {process.returncode}")
            status["state"] = "completed"
        except Exception as exc:
            status["state"] = "failed"
            status["error"] = str(exc)
            raise
        finally:
            try:
                await stop_and_drain(process, baseline, out)
            except Exception as exc:
                status["state"] = "failed"
                status["cleanup_error"] = str(exc)
                raise
            finally:
                status["elapsed_seconds"] = time.monotonic() - started
                RUNTIME.write_json(status_path, status)
    return status


def deployments(args: argparse.Namespace) -> list[Deployment]:
    if args.command == "smoke":
        return [Deployment("plain", 0), Deployment("think-off", 3)]
    chosen = json.loads(args.selection.read_text()) if args.selection else None
    specs = matrix("70b", args.command, args.block, chosen, args.partition, args.partitions)
    # Start the independent control early in the job. The timed arms retain matrix order.
    return [Deployment("plain-restart", 0)] + [
        Deployment(spec["arm"], spec["k"], tuple(spec["cells"])) for spec in specs
    ]


def correctness(
    args: argparse.Namespace,
    deployed: list[Deployment],
    statuses: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    out = args.output
    protocol = yaml.safe_load((args.campaign / "correctness-protocol.yaml").read_text())
    margins = protocol["validity_gates"]["greedy_correctness"]
    tolerance = GateTolerance(
        common_prefix_fraction_margin=margins["common_prefix_fraction_margin"],
        normalized_edit_distance_margin=margins["normalized_edit_distance_margin"],
        completion_token_difference_margin=margins["completion_token_difference_margin"],
    )
    gates = []
    checks = []
    for mode in MODES:
        def captures(name: str, mode: str = mode) -> tuple[Path, Path]:
            folder = out / name / "correctness" / mode
            return folder / "capture-1.json", folder / "capture-2.json"

        plain = captures("plain")
        restart = captures("plain-restart")
        controls = [plain, restart, *product(plain, restart)]
        for candidate in deployed:
            if not candidate.k or mode not in {cell["mode"] for cell in candidate.cells}:
                continue
            paths = captures(candidate.name)
            compare_capture_files(*paths, out / f"within-{candidate.name}-{mode}.json")
            pairs = []
            for repeat, treatment in enumerate(zip(plain, paths, strict=True), 1):
                report = run_correctness_gate(
                    treatment, controls, out / f"gate-{candidate.name}-{mode}-{repeat}.json",
                    tolerance,
                )
                pairs.append(report["passed"])
                checks.append({"mode": mode, "arm": candidate.arm, "k": candidate.k, **report})
            gates.append(
                {
                    "block": args.block,
                    "partition": args.partition,
                    "arm": candidate.arm,
                    "k": candidate.k,
                    "mode": mode,
                    "passed": all(pairs),
                    "deployment_id": statuses[candidate.name]["deployment_id"],
                    "plain_deployment_id": statuses["plain"]["deployment_id"],
                    "plain_restart_deployment_id": statuses["plain-restart"]["deployment_id"],
                }
            )
    return {
        "gates": gates,
        "calibrated_comparisons": checks,
        "passed": bool(gates) and all(gate["passed"] for gate in gates),
    }


def project(args: argparse.Namespace) -> None:
    screen = args.campaign / "screen"
    restart_seconds = []
    measured_overhead_seconds = []
    for path in sorted(screen.glob("block-*/partition-*/*/status.json")):
        status = json.loads(path.read_text())
        if status["state"] != "completed" or status.get("timing_exit_code", 0):
            raise ValueError(f"screen deployment is incomplete: {path.parent}")
        if path.parent.name == "plain-restart":
            restart_seconds.append(status["elapsed_seconds"])
        else:
            summaries = [
                json.loads(item.read_text())
                for item in path.parent.glob("cells/*/summary.json")
            ]
            if not summaries or not all(summary["valid"] for summary in summaries):
                raise ValueError(f"screen measurements are invalid: {path.parent}")
            wall = sum(summary["full_cell_wall_seconds"] for summary in summaries)
            measured_overhead_seconds.append(max(0, status["elapsed_seconds"] - wall))
    if not restart_seconds or not measured_overhead_seconds:
        raise ValueError("screen allocation timings are required for confirmation")
    # Allow 25% above the slowest observed startup and control times. The 90-minute
    # buffer below absorbs runtime rechecks, finishing work and timing uncertainty.
    restart_reserve = max(1200, math.ceil(1.25 * max(restart_seconds)))
    launch_reserve = max(1200, math.ceil(1.25 * max(measured_overhead_seconds)))
    budget = 10.5 - restart_reserve / 3600
    command = [
        sys.executable, "-m", "apertus_bench.dspark_paired", "project", "--size", "70b",
        "--root", str(screen), "--selection", str(args.selection), "--out", str(args.output),
        "--hour-budget", str(budget), "--launch-overhead-seconds", str(launch_reserve),
    ]
    write_json(
        args.output.with_name(f"{args.output.stem}-inputs.json"),
        {
            "argv": command,
            "plain_restart_seconds": restart_seconds,
            "measured_non_cell_seconds": measured_overhead_seconds,
            "plain_restart_reserve_seconds": restart_reserve,
            "launch_overhead_seconds": launch_reserve,
            "hour_budget_excluding_plain_restart": budget,
        },
    )
    subprocess.run(command, check=True)


async def run(args: argparse.Namespace) -> None:
    root, out = args.campaign, args.output
    stages = deployments(args)
    if args.command != "smoke":
        admitted = json.loads((root / "admitted-smoke.json").read_text())
        manifest, _, _ = load_corpus(root / "corpus")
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
        "vllm_version": version("vllm"),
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
    if args.command != "smoke":
        provenance.update(
            shared_source_revision=(REPO / "SHARED_REVISION").read_text().strip(),
            corpus_sha256=manifest["corpus_sha256"],
            gsm8k_references_sha256=manifest["gsm8k_references_sha256"],
            correctness_corpus_sha256=RUNTIME.sha256(root / "correctness-prompts.jsonl"),
            smoke=admitted,
            stage=args.command,
            block=args.block,
            partition=args.partition,
            partitions=args.partitions,
            selection_sha256=RUNTIME.sha256(args.selection) if args.selection else None,
        )
    if args.command == "matched":
        pins = root / "candidate-heads.json"
        selected = json.loads(args.selection.read_text())
        if selected.get("corpus_sha256") != provenance["corpus_sha256"]:
            raise ValueError("selection corpus differs from the timed corpus")
        provenance["reference_checkpoint_sha256"] = provenance.pop("checkpoint_sha256")
        provenance["reference_drafter_provenance"] = provenance.pop("drafter_provenance")
        provenance["candidate_heads"] = candidate_heads(pins, verify=True)
        provenance["candidate_heads_sha256"] = RUNTIME.sha256(pins)
    RUNTIME.write_json(out / "provenance.json", provenance)
    if not provenance["pinned_runtime"]["passed"]:
        raise RuntimeError("pinned runtime verification failed")
    RUNTIME.write_json(
        out / "matrix.json",
        [{"arm": stage.arm, "k": stage.k, "cells": stage.cells} for stage in stages],
    )
    statuses = {}
    for deployment in stages:
        name = deployment.name
        print(f"starting {name} on {provenance['node']}", flush=True)
        statuses[name] = await serve(args, deployment, out / name, provenance)
    if args.command != "smoke":
        result = correctness(args, stages, statuses)
        RUNTIME.write_json(out / "correctness.json", result)
    if args.command == "matched":
        current = candidate_heads(root / "candidate-heads.json", verify=True)
        if current != provenance["candidate_heads"]:
            raise ValueError("matched head identities changed during measurement")
    recheck = RUNTIME.recheck_runtime(root, out)
    invalid = [name for name, status in statuses.items() if status.get("timing_exit_code", 0)]
    RUNTIME.write_json(
        out / "allocation-status.json",
        {"timing_valid": not invalid, "invalid_arms": invalid, "runtime_passed": recheck["passed"]},
    )
    RUNTIME.artifact_manifest(out)
    if not recheck["passed"]:
        raise RuntimeError("pinned runtime recheck failed")
    if invalid:
        raise RuntimeError(f"invalid timed arms: {invalid}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze-heads")
    freeze.add_argument("parent", type=Path)
    freeze.add_argument("output", type=Path)
    prep = commands.add_parser("prepare")
    prep.add_argument("--campaign", required=True, type=lambda p: Path(p).resolve())
    prep.add_argument("--preflight", required=True, type=Path)
    prep.add_argument("--corpus", type=Path)
    prep.add_argument("--candidate-heads", type=Path)
    prep.add_argument("--native-smoke", type=Path)
    plan = commands.add_parser("project")
    plan.add_argument("--campaign", required=True, type=Path)
    plan.add_argument("--selection", required=True, type=Path)
    plan.add_argument("--output", required=True, type=Path)
    for stage in ("smoke", "screen", "confirm", "matched"):
        job = commands.add_parser(stage)
        job.add_argument("--campaign", required=True, type=lambda p: Path(p).resolve())
        job.add_argument("--output", required=True, type=lambda p: Path(p).resolve())
        if stage != "smoke":
            job.add_argument("--block", required=True, type=int)
            job.add_argument("--partition", type=int, default=1)
            job.add_argument("--partitions", type=int, default=1)
            job.add_argument("--selection", required=stage in {"confirm", "matched"}, type=Path)
            job.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze-heads":
        write_json(args.output, freeze_exports(args.parent, RUNTIME.TARGET_REVISION))
    elif args.command == "prepare":
        prepare(args)
    elif args.command == "project":
        project(args)
    elif getattr(args, "validate_only", False):
        deployments(args)
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
