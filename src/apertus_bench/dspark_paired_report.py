"""Validate paired DSpark cells, select draft lengths, and report confirmation."""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import task_speed
from .dspark_paired import (
    BLOCKS,
    HEADS,
    K_VALUES,
    LOADS,
    MODES,
    PREFERENCE,
    SEEDS,
    Cell,
    make_cell,
    matrix,
    read_json,
    selection_key,
    stage_cells,
    write_json,
)
from .workloads import file_sha256

MATCH_METADATA = (
    "size",
    "stage",
    "block",
    "partition",
    "partitions",
    "cell",
    "generation",
    "prompt_ids",
    "request_seed_rule",
    "chat_template_kwargs",
    "skip_special_tokens",
    "corpus_sha256",
    "gsm8k_references_sha256",
    "selection_sha256",
    "source_revision",
)
MATCH_EXTRA = (
    "target_model",
    "target_revision",
    "target_tensor_parallel_size",
    "physical_gpu",
    "node",
    "slurm_job_id",
    "image",
    "image_sha256",
    "container_image",
    "container_image_sha256",
    "native_template_sha256",
    "chat_template_sha256",
    "runtime_overlay_sha256",
)
KEY = tuple[int, str, int, str]


@dataclass(frozen=True)
class Record:
    metadata: dict[str, Any]
    summary: dict[str, Any]
    path: str

    @property
    def key(self) -> KEY:
        m = self.metadata
        return (m["block"], m["arm"], m["k"], m["cell"]["id"])

    @property
    def extra(self) -> dict[str, str]:
        return self.metadata["extra"]


def collect(root: Path, stage: str, requested_size: str | None) -> tuple[str, dict[KEY, Record]]:
    records = {}
    for path in sorted(root.rglob("summary.json")):
        metadata_path = path.with_name("metadata.json")
        if path.parent.parent.name != "cells" or not metadata_path.is_file():
            continue
        metadata = read_json(metadata_path)
        if metadata.get("stage") != stage:
            continue
        if requested_size is not None and metadata["size"] != requested_size:
            continue
        record = Record(metadata, read_json(path), str(path.parent.relative_to(root)))
        if record.key in records:
            raise ValueError(f"ambiguous repeated cell {record.key}; supply one attempt per cell")
        records[record.key] = record
    sizes = {r.metadata["size"] for r in records.values()}
    if not records:
        raise ValueError(f"no {stage} cells found in {root}")
    if len(sizes) != 1:
        raise ValueError(f"mixed target sizes in {root}; specify --size")
    for key in ("corpus_sha256", "gsm8k_references_sha256", "selection_sha256"):
        if len({r.metadata[key] for r in records.values()}) != 1:
            raise ValueError(f"{stage} cells disagree on {key}")
    for key in ("target_model", "target_revision", "target_tensor_parallel_size"):
        if len({r.extra[key] for r in records.values()}) != 1:
            raise ValueError(f"{stage} cells disagree on {key}")
    return sizes.pop(), records


def validate(record: Record, expected: Cell) -> None:
    summary = record.summary
    if record.metadata["cell"] != expected.to_dict():
        raise ValueError("cell differs from the frozen matrix")
    if summary["requests"]["attempted"] != expected.requests:
        raise ValueError("request count differs from the frozen matrix")
    if summary["warmup"]["requests"] != expected.warmup_requests or summary["warmup"]["failed"]:
        raise ValueError("warmup did not match the frozen matrix")
    if not summary["valid"]:
        raise ValueError(", ".join(summary["reasons"]))
    if summary["requests"]["success_rate"] < 0.99:
        raise ValueError("request success below 99%")
    if summary["tokens"]["output_tokens_per_second"] <= 0:
        raise ValueError("output throughput unavailable")
    spec = summary["speculative_decoding"]
    active = spec.get("drafts", 0) > 0 and spec.get("draft_tokens", 0) > 0
    if active != (record.metadata["arm"] != "plain"):
        raise ValueError("activity of speculative decoding differs from the arm configuration")


def validate_pair(numerator: Record, denominator: Record, expected: Cell) -> None:
    for record in (numerator, denominator):
        validate(record, expected)
    for key in MATCH_METADATA:
        if numerator.metadata[key] != denominator.metadata[key]:
            raise ValueError(f"unmatched {key}")
    for key in MATCH_EXTRA:
        if numerator.extra.get(key) != denominator.extra.get(key):
            raise ValueError(f"unmatched {key}")
    for key in ("node", "physical_gpu", "slurm_job_id", "deployment_id"):
        if not numerator.extra.get(key) or not denominator.extra.get(key):
            raise ValueError(f"missing {key} provenance")
    if numerator.extra["deployment_id"] == denominator.extra["deployment_id"]:
        raise ValueError("arms must have independent deployments")


def view(record: Record) -> dict:
    summary = record.summary
    result = {
        "arm": record.metadata["arm"],
        "k": record.metadata["k"],
        "deployment_id": record.extra["deployment_id"],
        "checkpoint_sha256": record.extra.get("checkpoint_sha256"),
        "path": record.path,
        "requests": summary["requests"],
        "output_tokens_s": summary["tokens"]["output_tokens_per_second"],
        "requests_s": summary["requests"]["requests_per_second"],
        "latency_ms": summary["latency_ms"],
        "quality": summary["quality"],
        "speculative_decoding": summary["speculative_decoding"],
        "load": summary["load"],
        "client": summary["client"],
        "wall_seconds": summary["wall_seconds"],
    }
    if record.metadata["cell"]["concurrency"] == 128:
        load = summary["load"]
        result["saturation"] = {
            "queued_during_cell": (load.get("waiting") or {}).get("max", 0) > 0,
            "kv_cache_peak": (load.get("kv_cache_usage") or {}).get("max"),
            "preemptions": load.get("preemptions"),
            "peak_running": (load.get("running") or {}).get("max"),
            "peak_waiting": (load.get("waiting") or {}).get("max"),
        }
    return result


def ratio(x: float | None, y: float | None) -> float | None:
    return x / y if x is not None and y else None


def pair(numerator: Record, denominator: Record, cell: Cell) -> dict:
    validate_pair(numerator, denominator, cell)
    n, d = view(numerator), view(denominator)
    result = {
        "block": numerator.metadata["block"],
        "partition": numerator.metadata["partition"],
        "node": numerator.extra["node"],
        "physical_gpu": numerator.extra["physical_gpu"],
        "slurm_job_id": numerator.extra["slurm_job_id"],
        "numerator": n,
        "denominator": d,
        "speedup": n["output_tokens_s"] / d["output_tokens_s"],
        "requests_s_ratio": ratio(n["requests_s"], d["requests_s"]),
    }
    for metric in ("ttft", "tpot", "e2e"):
        for quantile in ("p50", "p95"):
            result[f"{quantile}_{metric}_ratio"] = ratio(
                n["latency_ms"][metric][quantile], d["latency_ms"][metric][quantile]
            )
    for key in ("completion_rate", "truncation_rate", "gsm8k_accuracy"):
        first, second = n["quality"][key], d["quality"][key]
        result[f"{key}_delta"] = (
            first - second if first is not None and second is not None else None
        )
    return result


def find_pair(
    records: dict[KEY, Record],
    cell: Cell,
    block: int,
    numerator: tuple[str, int],
    denominator: tuple[str, int],
    missing: list[dict],
    rejected: list[dict],
) -> dict | None:
    keys = [(block, *arm, cell.id) for arm in (numerator, denominator)]
    identity = {
        "block": block,
        "cell": cell.to_dict(),
        "numerator": list(numerator),
        "denominator": list(denominator),
    }
    absent = [list(key) for key in keys if key not in records]
    if absent:
        missing.append({**identity, "missing_cells": absent})
        return None
    try:
        return pair(records[keys[0]], records[keys[1]], cell)
    except (KeyError, ValueError) as error:
        rejected.append({**identity, "reason": str(error)})
        return None


def select(args: argparse.Namespace) -> None:
    size, records = collect(args.root, "screen", args.size)
    selected, comparisons, missing, rejected = {}, {}, [], []
    for arm in HEADS[size]:
        for mode in MODES:
            for concurrency in LOADS:
                key = selection_key(arm, mode, concurrency)
                cells = [
                    cell
                    for cell in stage_cells("screen", 1)
                    if cell.mode == mode and cell.concurrency == concurrency
                ]
                by_k = {}
                for k in K_VALUES:
                    effects = []
                    for block in range(1, BLOCKS["screen"] + 1):
                        for cell in cells:
                            item = find_pair(
                                records, cell, block, (arm, k), ("plain", 0), missing, rejected
                            )
                            if item:
                                rates = [
                                    item[a]["output_tokens_s"] for a in ("numerator", "denominator")
                                ]
                                effects.append(
                                    {
                                        "block": block,
                                        "slice": cell.slice,
                                        "rate": rates[0],
                                        "plain_rate": rates[1],
                                        "node": item["node"],
                                        "slurm_job_id": item["slurm_job_id"],
                                    }
                                )
                    by_k[str(k)] = {
                        "throughput_geomean": (
                            statistics.geometric_mean([item["rate"] for item in effects])
                            if len(effects) == len(cells) * BLOCKS["screen"]
                            else None
                        ),
                        "effects": effects,
                    }
                comparisons[key] = by_k
                k3, k7 = (by_k[str(k)]["throughput_geomean"] for k in K_VALUES)
                if k3 is not None and k7 is not None:
                    selected[key] = 3 if k3 >= PREFERENCE * max(k3, k7) else 7
    complete = not missing and not rejected
    write_json(
        args.out,
        {
            "size": size,
            "complete": complete,
            "selected": selected,
            "comparisons": comparisons,
            "missing": missing,
            "rejected": rejected,
            "corpus_sha256": next(iter(records.values())).metadata["corpus_sha256"],
            "rule": "Geometric mean over the six slice throughputs and two deployment blocks. "
            "Choose k=3 if its throughput is at least 95% of the faster setting.",
        },
    )
    if not complete:
        raise SystemExit("screen is incomplete or invalid")


def selected_k(selection: dict, arm: str, cell: Cell) -> int:
    if arm == "plain":
        return 0
    if cell.concurrency == 128:
        return 3
    return selection["selected"][selection_key(arm, cell.mode, cell.concurrency)]


def deployment_effects(pairs: list[dict], expected: int) -> dict:
    effects = [item["speedup"] for item in pairs]
    if len({item["slurm_job_id"] for item in pairs}) != len(pairs):
        raise ValueError("same allocation repeated as independent blocks")
    for arm in ("numerator", "denominator"):
        if len({item[arm]["deployment_id"] for item in pairs}) != len(pairs):
            raise ValueError(f"same {arm} deployment repeated as independent blocks")
    return {
        "observed_blocks": len(effects),
        "expected_blocks": expected,
        "speedup_geomean": statistics.geometric_mean(effects) if effects else None,
        "bootstrap_95": task_speed.interval(effects) if len(effects) == expected else None,
    }


def sampled_summary(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(dict)
    for row in rows:
        if row["sampler"] == "sample":
            key = tuple(
                row[k] for k in ("slice", "mode", "concurrency", "numerator_arm", "denominator_arm")
            )
            grouped[key][row["seed"]] = row
    results = []
    for key, seed_rows in grouped.items():
        label, mode, concurrency, numerator, denominator = key
        blocks = defaultdict(dict)
        for seed, row in seed_rows.items():
            for pair_data in row["pairs"]:
                blocks[pair_data["block"]][seed] = pair_data
        block_effects = []
        for block, by_seed in sorted(blocks.items()):
            if set(by_seed) != set(SEEDS):
                continue
            block_effects.append(
                {
                    "block": block,
                    "speedup": statistics.geometric_mean(
                        [data["speedup"] for data in by_seed.values()]
                    ),
                    "quality": {
                        arm: {
                            metric: statistics.fmean(values)
                            if values and values[0] is not None
                            else None
                            for metric in ("completion_rate", "truncation_rate", "gsm8k_accuracy")
                            if (
                                values := [
                                    data[arm]["quality"][metric] for data in by_seed.values()
                                ]
                            )
                        }
                        for arm in ("numerator", "denominator")
                    },
                }
            )
        ratios = [row["speedup"] for row in block_effects]
        results.append(
            {
                "slice": label,
                "mode": mode,
                "concurrency": concurrency,
                "numerator_arm": numerator,
                "denominator_arm": denominator,
                "pairs": block_effects,
                "speedup_geomean": statistics.geometric_mean(ratios) if ratios else None,
                "bootstrap_95": task_speed.interval(ratios)
                if len(ratios) == BLOCKS["confirm"]
                else None,
                "per_seed": {str(seed): row["observed_blocks"] for seed, row in seed_rows.items()},
            }
        )
    return results


def report(args: argparse.Namespace) -> None:
    if args.selection is None:
        raise ValueError("report requires the frozen --selection used for confirmation")
    selection = read_json(args.selection)
    size, records = collect(args.root, "confirm", args.size or selection["size"])
    if not selection.get("complete") or size != selection["size"]:
        raise ValueError("selection must be complete and match the confirmation size")
    if next(iter(records.values())).metadata["selection_sha256"] != file_sha256(args.selection):
        raise ValueError("selection digest differs from confirmation")
    if next(iter(records.values())).metadata["corpus_sha256"] != selection["corpus_sha256"]:
        raise ValueError("corpus digest differs between selection and confirmation")
    missing, rejected, rows = [], [], []
    comparisons = [(arm, "plain") for arm in HEADS[size]]
    if size == "8b":
        comparisons.append(("think-off", "think-on"))
    for cell in stage_cells("confirm", 1):
        for numerator, denominator in comparisons:
            n = (numerator, selected_k(selection, numerator, cell))
            d = (denominator, selected_k(selection, denominator, cell))
            pairs = []
            for block in range(1, BLOCKS["confirm"] + 1):
                effect = find_pair(records, cell, block, n, d, missing, rejected)
                if effect:
                    pairs.append(effect)
            try:
                stats = deployment_effects(pairs, BLOCKS["confirm"])
            except ValueError as error:
                rejected.append(
                    {"cell": cell.to_dict(), "numerator": n, "denominator": d, "reason": str(error)}
                )
                pairs = []
                stats = deployment_effects(pairs, BLOCKS["confirm"])
            rows.append(
                {
                    **cell.to_dict(),
                    "numerator_arm": numerator,
                    "denominator_arm": denominator,
                    "selected_k": n[1],
                    "denominator_k": d[1],
                    "pairs": pairs,
                    **stats,
                }
            )
    write_json(
        args.out,
        {
            "size": size,
            "complete": not missing and not rejected,
            "missing": missing,
            "rejected": rejected,
            "corpus_sha256": selection["corpus_sha256"],
            "selection_sha256": file_sha256(args.selection),
            "rows": rows,
            "sampling": sampled_summary(rows),
            "interval": "Exact percentile 95% bootstrap of the geometric mean of independent "
            "deployment-block effects. Sampled aggregates weight seeds equally within a block.",
        },
    )


def projected_cell_seconds(cell: Cell, summary: dict, screen: Cell) -> float:
    warmup = summary["warmup"]["wall_seconds"] * cell.warmup_requests / screen.warmup_requests
    timed = summary["wall_seconds"] * cell.requests / screen.requests
    remaining = max(
        0,
        summary["full_cell_wall_seconds"]
        - summary["wall_seconds"]
        - summary["warmup"]["wall_seconds"],
    )
    return (warmup + timed + remaining) * (1.80 if cell.sampler == "sample" else 1.35)


def project(args: argparse.Namespace) -> None:
    selection = read_json(args.selection)
    size, records = collect(args.root, "screen", args.size or selection["size"])
    if not selection.get("complete") or size != selection["size"]:
        raise ValueError("projection requires a complete screen selection")
    if args.hour_budget <= 0 or args.launch_overhead_seconds < 0:
        raise ValueError("projection hour budget must be positive and overhead nonnegative")
    durations = {}
    for partition_count in range(1, len(stage_cells("confirm", 1)) // 2 + 1):
        blocks = {}
        for block in range(1, BLOCKS["confirm"] + 1):
            partitions = []
            for part in range(1, partition_count + 1):
                definitions = matrix(size, "confirm", block, selection, part, partition_count)
                estimates = []
                for definition in definitions:
                    arm, k = definition["arm"], definition["k"]
                    timing_s = 0.0
                    for fields in definition["cells"]:
                        cell = Cell(**{key: value for key, value in fields.items() if key != "id"})
                        screen = make_cell(
                            "screen", cell.slice, cell.mode, min(32, cell.concurrency)
                        )
                        matched = [
                            records[(rep, arm, k, screen.id)]
                            for rep in range(1, BLOCKS["screen"] + 1)
                        ]
                        for record in matched:
                            validate(record, screen)
                        estimate = max(
                            projected_cell_seconds(cell, record.summary, screen)
                            for record in matched
                        )
                        timing_s += estimate
                    estimates.append(
                        {
                            "arm": arm,
                            "k": k,
                            "cells": len(definition["cells"]),
                            "timing_seconds": timing_s,
                            "wall_seconds": timing_s + args.launch_overhead_seconds,
                        }
                    )
                partitions.append(
                    {
                        "partition": part,
                        "arms": estimates,
                        "hours": sum(arm["wall_seconds"] for arm in estimates) / 3600,
                    }
                )
            blocks[str(block)] = partitions
        peak = max(part["hours"] for parts in blocks.values() for part in parts)
        durations[str(partition_count)] = {"blocks": blocks, "max_hours": peak}
        if peak <= args.hour_budget:
            break
    recommendation = next(
        (int(p) for p, data in durations.items() if data["max_hours"] <= args.hour_budget), None
    )
    write_json(
        args.out,
        {
            "size": size,
            "recommended_partitions": recommendation,
            "options": durations,
            "hour_budget": args.hour_budget,
            "launch_overhead_seconds": args.launch_overhead_seconds,
            "method": "Max across screen blocks, scale warmup/timed seconds by request counts; "
            "use C32 throughput for C128. Multiply per-cell time by 1.35 for greedy or 1.80 for "
            "sampling, then add launch/control overhead to each deployment.",
        },
    )
    if recommendation is None:
        raise SystemExit("no partition count fits the projection budget")
