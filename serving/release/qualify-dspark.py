"""Qualify the three frozen Apertus DSpark heads inside a compute allocation."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
from dataclasses import replace
from pathlib import Path

from apertus_bench.correctness import compare_captures, run_correctness_gate
from apertus_bench.node_sweep import build_plan, run_plan
from apertus_bench.workloads import file_sha256, load_prompts

HISTORICAL_OPB = "186d38cdcb6f40c26cdfad227ef4c41366d89c1b332441c7a370f0bdc272ad3b"


def write_json(path: Path, payload: object) -> None:
    with path.open("x") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def install_smoke(output: Path, selected: list[dict]) -> set[str]:
    with output.open("x") as handle:
        for row in selected:
            handle.write(json.dumps(row) + "\n")
    return {prompt.id for prompt in load_prompts(output)}


def make_plan(args: argparse.Namespace) -> tuple[dict, dict[str, set[str]]]:
    stage = args.stage
    manifest = json.loads(args.manifest.read_text())
    reference = manifest[f"{stage}-off"]
    tp = reference["tensor_parallel_size"]
    revision = reference["target_revision"]
    target_id = reference["target"]
    target = args.target_root / target_id.rsplit("/", 1)[1]
    if (target / ".revision").read_text().strip() != revision:
        raise ValueError(f"unexpected target revision at {target}")
    environment = {
        "FLASHINFER_WORKSPACE_BASE": "{arm_dir}/flashinfer",
        "XDG_CACHE_HOME": "{arm_dir}/xdg",
        "VLLM_CONFIG_ROOT": "{arm_dir}/config-cache",
        "VLLM_NO_USAGE_STATS": "1",
        "HF_HUB_OFFLINE": "1",
    }
    arm_base = {
        "tensor_parallel_size": tp,
        "env": environment,
        "metadata": {
            "target_model": target_id,
            "target_revision": revision,
            "target_tensor_parallel_size": str(tp),
        },
        "vllm_args": ["--dtype", "bfloat16"],
    }
    arms = [{**arm_base, "name": "plain", "method": "baseline"}]
    identities = {}
    arms_to_test = (("off", 3), ("off", 7), ("on", 7)) if stage == "8b" else (("off", 3),)
    if args.card_smoke:
        arms = []
        arms_to_test = (("off", 3), ("on", 7))
    elif args.thinking_on_k3:
        arms_to_test = (("on", 3),)
    for mode, k in arms_to_test:
        release = manifest[f"{stage}-{mode}"]
        head = Path(release["checkpoint_dir"])
        if stage == "70b" and args.large_head is not None:
            head = args.large_head
        if mode not in identities:
            hashes = {name: file_sha256(head / name) for name in release["sha256"]}
            if hashes != release["sha256"]:
                raise ValueError(f"hash mismatch for {head}")
            identities[mode] = {"path": str(head), "sha256": hashes}
        arms.append(
            {
                **arm_base,
                "name": f"{mode}-k{k}",
                "method": "dspark",
                "drafter": str(head),
                "k": k,
                "metadata": {
                    **arm_base["metadata"],
                    "checkpoint_sha256": release["checkpoint_sha256"],
                },
            }
        )
    smoke_path = args.output / "smoke.jsonl"
    if stage == "8b":
        opb = args.workloads / "opb-heldout.jsonl"
        actual = file_sha256(opb)
        if actual != HISTORICAL_OPB:
            raise ValueError(f"historical OPB workload changed: {actual}")
        off = records(opb)[:6]
        probe_on = args.workloads / "probe-speculator-benchmarks-thinking.jsonl"
        on = records(probe_on)[:6]
        smoke_ids = install_smoke(smoke_path, off + on)
        on_ids = {str(row["id"]) for row in on}
        modes = {"off": smoke_ids - on_ids, "on": on_ids}
        probes = [
            ("off", args.workloads / "probe-speculator-benchmarks.jsonl", ("probe",), 64, 384),
            ("on", probe_on, ("probe",), 64, 1024),
        ]
    else:
        probes = [("off", args.large_probe, ("probe-math", "probe-humaneval"), 8, 384)]
        rows = records(args.large_probe)
        selected = [
            next(row for row in rows if row["workload"] == label)
            for label in (
                "probe-math",
                "probe-humaneval",
                "lang-eng",
                "lang-deu",
                "multi-turn",
                "json-schema",
            )
        ]
        modes = {"off": install_smoke(smoke_path, selected)}
    tests = [
        {
            "label": f"{mode}-{workload}",
            "workload": workload,
            "workloads_file": str(path),
            "concurrencies": [8],
            "min_requests": count,
            "requests_per_slot": 1,
            "max_tokens": cap,
            "generation": {"temperature": 0, "top_p": 1, "seed": 1},
        }
        for mode, path, workloads, count, cap in probes
        for workload in workloads
    ]
    input_hashes = {str(path): file_sha256(path) for _, path, _, _, _ in probes}
    input_hashes[str(smoke_path)] = file_sha256(smoke_path)
    if stage == "8b":
        input_hashes[str(opb)] = HISTORICAL_OPB
    write_json(
        args.output / "identities.json",
        {
            "heads": identities,
            "corpora_sha256": input_hashes,
            "target_revision": revision,
            "manifest_sha256": file_sha256(args.manifest),
            "target": str(target),
            "target_config_sha256": file_sha256(target / "config.json"),
            "target_chat_template_sha256": file_sha256(target / "chat_template.jinja"),
        },
    )
    spec = {
        "name": f"release-dspark-{stage}",
        "stage": stage,
        "target_model": str(target),
        "engine": {"max_num_batched_tokens": 16384, "max_num_seqs": 256},
        "captures": {"workloads_file": str(smoke_path), "repeats": 2, "max_tokens": 384},
        "loadtests": tests,
        "arms": arms,
    }
    return spec, modes


async def run_repeats(spec: dict, output: Path, stage: str, *, card_smoke: bool) -> bool:
    first = build_plan(spec)
    serve = Path(__file__).with_name("serve-dspark.sh").resolve()
    for raw, arm in zip(spec["arms"], first.arms, strict=True):
        if raw["method"] == "dspark":
            mode = arm.name.rsplit("-k", 1)[0]
            arm.serve_argv = [str(serve), f"{stage}-{mode}", spec["target_model"], raw["drafter"]]
            arm.served_model = "apertus-dspark"
            default_k = 7 if mode == "on" else 3
            if raw["k"] != default_k:
                arm.env = {**arm.env, "DSPARK_NUM_SPECULATIVE_TOKENS": str(raw["k"])}

    write_json(output / "spec.json", spec)
    first.name += "-a"
    if card_smoke:
        first = replace(first, correctness_captures=None)
        outcomes = await run_plan(first, output / "a")
    else:
        # Both restarts capture the workload. Only the first runs acceptance probes.
        second = replace(copy.deepcopy(first), name=f"{spec['name']}-b", loadtests=[])
        if stage == "8b":
            second.gpu_order = [3, 2, 1, 0]
        outcomes = await run_plan(first, output / "a")
        outcomes.extend(await run_plan(second, output / "b"))
    return all(arm["status"] == "ok" for arm in outcomes)


async def restart_plain(reference: Path, output: Path) -> None:
    source = reference / "spec.json"
    spec = json.loads(source.read_text())
    plain = [arm for arm in spec["arms"] if arm["method"] == "baseline"]
    if spec["stage"] != "70b" or len(plain) != 1:
        raise ValueError("expected a 70B qualification manifest with one plain arm")
    smoke = Path(spec["captures"]["workloads_file"])
    identities = json.loads((reference / "identities.json").read_text())
    smoke_sha = file_sha256(smoke)
    if smoke_sha != identities["corpora_sha256"][str(smoke)]:
        raise ValueError(f"greedy workload digest changed: {smoke}")
    spec["name"] += "-plain-restart"
    spec["arms"] = plain
    plan = replace(build_plan(spec), loadtests=[])
    spec["loadtests"] = []
    write_json(output / "spec.json", spec)
    write_json(
        output / "reference.json",
        {
            "spec": str(source),
            "spec_sha256": file_sha256(source),
            "smoke_sha256": smoke_sha,
            "identities_sha256": file_sha256(reference / "identities.json"),
        },
    )
    outcomes = await run_plan(plan, output / "b")
    if len(outcomes) != 1 or outcomes[0]["status"] != "ok":
        raise SystemExit("restarted 70B plain serving arm failed")


def summarize_acceptance(output: Path, spec: dict) -> bool:
    rows = []
    for arm in spec["arms"]:
        if arm["method"] != "dspark":
            continue
        mode = arm["name"].rsplit("-k", 1)[0]
        for test in spec["loadtests"]:
            if not test["label"].startswith(f"{mode}-"):
                continue
            summary = (
                output
                / "a"
                / arm["name"]
                / test["label"]
                / test["workload"]
                / "c8"
                / "summary.json"
            )
            payload = json.loads(summary.read_text()) if summary.exists() else {}
            metrics = payload.get("speculative_decoding", {})
            requests = payload.get("requests", {})
            rows.append(
                {
                    "arm": arm["name"],
                    "probe": test["label"],
                    "requests": requests,
                    "metrics": metrics,
                    "passed": (
                        requests.get("success_rate") == 1
                        and metrics.get("drafts", 0) > 0
                        and metrics.get("accepted_tokens", 0) > 0
                    ),
                }
            )
    write_json(output / "acceptance-summary.json", rows)
    return bool(rows) and all(row["passed"] for row in rows)


def summarize(output: Path, modes: dict[str, set[str]], spec: dict) -> None:
    summary = []
    report_dir = output / "calibrated"
    report_dir.mkdir()
    for arm in spec["arms"][1:]:
        name = arm["name"]
        mode = name.rsplit("-k", 1)[0]
        captures = {}
        for deployment in ("a", "b"):
            for serving_arm in ("plain", name):
                for repeat in (1, 2):
                    source = (
                        output / deployment / serving_arm / "correctness" / f"capture-{repeat}.json"
                    )
                    if not source.exists():
                        continue
                    payload = json.loads(source.read_text())
                    payload["cases"] = [
                        case for case in payload["cases"] if case["prompt_id"] in modes[mode]
                    ]
                    filtered = report_dir / f"{name}-{deployment}-{serving_arm}-{repeat}.json"
                    write_json(filtered, payload)
                    captures[deployment, serving_arm, repeat] = filtered
        if len(captures) < 8:
            summary.append({"arm": name, "complete": False})
            continue
        plain = [captures[d, "plain", r] for d in ("a", "b") for r in (1, 2)]
        speculated = [captures[d, name, r] for d in ("a", "b") for r in (1, 2)]
        controls = [(plain[0], plain[1]), (plain[2], plain[3]), (plain[0], plain[2])]
        matched = controls + [
            (speculated[0], speculated[1]),
            (speculated[2], speculated[3]),
            (speculated[0], speculated[2]),
        ]
        for index, pair in enumerate(zip(plain, speculated, strict=True), start=1):
            historical = run_correctness_gate(
                pair, matched, report_dir / f"{name}-{index}-historical-gate.json"
            )
            plain_only = run_correctness_gate(
                pair, controls, report_dir / f"{name}-{index}-plain-control-gate.json"
            )
            summary.append(
                {
                    "arm": name,
                    "comparison": index,
                    "historical_gate_passed": historical["passed"],
                    "plain_control_gate_passed": plain_only["passed"],
                    "treatment": historical["treatment"],
                    "controls": historical["controls"],
                    "checks": historical["checks"],
                }
            )
        plain_restart = compare_captures(
            json.loads(plain[0].read_text()), json.loads(plain[2].read_text())
        )
        if not plain_restart["all_exact"]:
            print(f"{name}: plain changes across independent deployments")
    write_json(output / "greedy-summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("8b", "70b"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--target-root", type=Path)
    parser.add_argument("--workloads", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--large-head", type=Path)
    parser.add_argument("--large-probe", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--card-smoke", action="store_true", help="smoke both 8B card commands")
    mode.add_argument(
        "--thinking-on-k3", action="store_true", help="qualify the 8B thinking-on fallback"
    )
    mode.add_argument(
        "--plain-restart-from",
        type=Path,
        help="repeat only the prior 70B plain greedy capture with its recorded recipe",
    )
    args = parser.parse_args()
    if args.stage != "8b" and (args.card_smoke or args.thinking_on_k3):
        parser.error("--card-smoke and --thinking-on-k3 are only for 8B")
    if args.plain_restart_from and args.stage != "70b":
        parser.error("--plain-restart-from is only for 70B")
    if not args.plain_restart_from:
        for option in ("target_root", "workloads", "manifest", "large_probe"):
            if getattr(args, option) is None:
                parser.error(f"--{option.replace('_', '-')} is required for a fresh qualification")
    os.umask(0o077)
    args.output.mkdir(exist_ok=False)
    if args.plain_restart_from:
        asyncio.run(restart_plain(args.plain_restart_from, args.output))
        return
    spec, modes = make_plan(args)
    operational_success = asyncio.run(
        run_repeats(spec, args.output, args.stage, card_smoke=args.card_smoke)
    )
    if not args.card_smoke:
        summarize(args.output, modes, spec)
    acceptance_success = summarize_acceptance(args.output, spec)
    if not operational_success or not acceptance_success:
        raise SystemExit("one or more serving arms or matching acceptance probes failed")


if __name__ == "__main__":
    main()
