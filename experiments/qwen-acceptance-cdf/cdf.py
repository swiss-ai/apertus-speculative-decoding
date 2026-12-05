"""Recover exact served and greedy-replay distributions of accepted draft counts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from apertus_tree.shape_aggregate import walk

BUDGETS = (3, 5, 7)
SOURCE_DEPTH = 7
EOS = "eos"
LIMIT = "length_cap"
STOP = "other_stop"


def distribution(workload, k, source, sampling, counts, requests, **metadata):
    n = sum(counts)
    if len(counts) != k + 1 or min(counts) < 0 or n <= 0:
        raise ValueError(f"invalid histogram for {workload}, {source}, k={k}")
    cumsum = np.cumsum(counts).tolist()
    return {
        "workload": workload,
        "source": source,
        "sampling": sampling,
        "k": k,
        "requests": requests,
        "steps": n,
        "counts": counts,
        "cdf": [v / n for v in cumsum],
        "mean_accepted_drafts": sum(i * v for i, v in enumerate(counts)) / n,
        **metadata,
    }


def integer_count(count):
    if not math.isfinite(count) or count < 0 or count != int(count):
        raise ValueError(f"invalid counter value {count}")
    return int(count)


def served_cells(root, workloads):
    from apertus_bench.prometheus import parse_speculative_snapshot, speculative_delta

    rows = []
    for mode, suffix in (("greedy", "greedy"), ("temperature_1", "t1")):
        for k in (3, 7):
            arm = root / f"k{k}-{suffix}" / "cells"
            if {p.name for p in arm.iterdir() if p.is_dir()} != set(workloads):
                raise ValueError(f"unexpected workload coverage in {arm}")
            for workload in workloads:
                cell = arm / workload / workload / "c1"
                before, after = (
                    parse_speculative_snapshot((cell / f"metrics_{when}.prom").read_text())
                    for when in ("before", "after")
                )
                delta = speculative_delta(before, after)
                summary = json.loads((cell / "summary.json").read_text())
                if delta != summary["speculative_decoding"]:
                    raise ValueError(f"counter deltas differ from cell summary {cell}")
                total = integer_count(delta["drafts"])
                width = integer_count(delta["draft_tokens"])
                positions = delta["acceptance_rate_per_position"]
                if set(positions) != {str(i) for i in range(k)} or width != k * total:
                    raise ValueError(f"unexpected proposal widths at {cell}")
                prefix = [total]
                for i in range(k):
                    pos = (
                        after.accepted_tokens_per_position[i]
                        - before.accepted_tokens_per_position[i]
                    )
                    prefix.append(integer_count(pos))
                prefix.append(0)
                counts = [a - b for a, b in zip(prefix[:-1], prefix[1:], strict=True)]
                if sum(prefix[1:]) != integer_count(delta["accepted_tokens"]):
                    raise ValueError(f"accepted count mismatch at {cell}")
                requests = summary["requests"]["successful"]
                if requests != 32 or summary["requests"]["failed"]:
                    raise ValueError(f"incomplete requests at {cell}")
                metadata = {
                    "short_steps": 0,
                    "finish_counts": None,
                    "draft_tokens": width,
                    "accepted_tokens": integer_count(delta["accepted_tokens"]),
                }
                rows.append(distribution(workload, k, "served", mode, counts, requests, **metadata))
                if k == SOURCE_DEPTH:
                    clipped = [*counts[:5], sum(counts[5:])]
                    rows.append(
                        distribution(
                            workload,
                            5,
                            "same_k7_steps_clipped",
                            mode,
                            clipped,
                            requests,
                            short_steps=0,
                            finish_counts=None,
                            source_k=SOURCE_DEPTH,
                        )
                    )
    return rows


def greedy_cases(capture_root, eos_ids):
    cases = {}
    for shard in range(4):
        path = capture_root / f"shard-{shard}.json"
        capture = json.loads(path.read_text())
        if capture["mode"] != "plain" or capture["ignore_eos"]:
            raise ValueError(f"unexpected generation mode in {path}")
        for entry in capture["cases"]:
            identity = entry["id"]
            key = hashlib.sha256(identity.encode()).hexdigest()[:16]
            tokens = entry["token_ids"]
            finish = entry["finish_reason"]
            if finish == "stop":
                reason = EOS if tokens and tokens[-1] in eos_ids else STOP
            elif finish == "length" and len(tokens) == entry["max_tokens"]:
                reason = LIMIT
            else:
                raise ValueError(f"unsupported finish reason in {path}: {finish}")
            if key in cases:
                raise ValueError(f"duplicate case in {path}")
            cases[key] = (len(tokens), reason, entry["prompt_ids_sha256"])
    return cases


def greedy_replay(shape_root, cases, aggregate):
    counts = Counter()
    full = Counter()
    endings = Counter()
    short = Counter()
    short_exhausted = Counter()
    no_anchors = Counter()
    seen = set()
    for shard in range(4):
        with np.load(shape_root / f"shard-{shard}.npz", allow_pickle=False) as data:
            match = data["dspark_match"]
            gens = data["seq_gen"]
            offsets = np.concatenate(([0], np.cumsum(gens - 1)))
            if match.shape != (offsets[-1], SOURCE_DEPTH) or (gens < 1).any():
                raise ValueError(f"invalid shape archive shard {shard}")
            for i, (workload, key, generated) in enumerate(
                zip(
                    data["seq_workload"],
                    data["seq_sha"],
                    gens,
                    strict=True,
                )
            ):
                if key in seen or generated != cases[key][0]:
                    raise ValueError(f"unexpected capture identity or length in shard {shard}")
                seen.add(key)
                reason = cases[key][1]
                endings[workload, reason] += 1
                seq = match[offsets[i] : offsets[i + 1]]
                no_anchors[workload] += int(not len(seq))
                available = np.arange(len(seq), 0, -1)
                known = np.arange(SOURCE_DEPTH) < available[:, None]
                if (
                    not np.array_equal(np.isfinite(seq), known)
                    or not np.isin(seq[known], (0, 1)).all()
                ):
                    raise ValueError(f"invalid match at a captured boundary in shard {shard}")
                for k in BUDGETS:
                    for anchor, accepted in walk(seq, k):
                        counts[workload, k, accepted] += 1
                        remaining = available[anchor]
                        if remaining < k:
                            short[workload, k, reason] += 1
                            short_exhausted[workload, k, reason] += int(accepted == remaining)
                        else:
                            full[workload, k, accepted] += 1
    if seen != set(cases):
        raise ValueError("shape replay and plain capture identities differ")
    rows = []
    for workload, entry in aggregate.items():
        finish_counts = {r: endings[workload, r] for r in (EOS, LIMIT, STOP)}
        if sum(finish_counts.values()) != entry["sequences"]:
            raise ValueError(f"capture request totals differ for {workload}")
        for k in BUDGETS:
            hist = [counts[workload, k, a] for a in range(k + 1)]
            full_hist = [full[workload, k, a] for a in range(k + 1)]
            archived = entry["dspark"]["chain"][f"k{k}"]
            if hist != archived["tokens_per_step_hist"] or sum(hist) != archived["steps"]:
                raise ValueError(f"archived replay counts differ for {workload} k={k}")
            short_steps = {r: short[workload, k, r] for r in finish_counts}
            if sum(full_hist) + sum(short_steps.values()) != sum(hist):
                raise ValueError(f"replay step totals differ for {workload} k={k}")
            rows.append(
                distribution(
                    workload,
                    k,
                    "greedy_trace_replay",
                    "greedy",
                    hist,
                    sum(finish_counts.values()),
                    requests_without_draft_anchor=no_anchors[workload],
                    short_steps=sum(short_steps.values()),
                    finish_counts=finish_counts,
                    short_steps_by_finish=short_steps,
                    short_steps_accepting_all_available={
                        r: short_exhausted[workload, k, r] for r in finish_counts
                    },
                    full_width_steps=sum(full_hist),
                    full_width_counts=full_hist,
                )
            )
    return rows


def write_json(path, data):
    with path.open("x") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="source", required=True)
    served = subparsers.add_parser("served")
    served.add_argument("--gate", type=Path, required=True)
    replay = subparsers.add_parser("replay")
    replay.add_argument("--shape", type=Path, required=True)
    replay.add_argument("--captures", type=Path, required=True)
    replay.add_argument("--target-contract", type=Path, required=True)
    args = parser.parse_args()
    aggregate = json.loads(args.aggregate.read_text())["workloads"]
    if len(aggregate) != 28:
        raise ValueError("unexpected source workload coverage")
    if args.source == "served":
        rows = served_cells(args.gate, aggregate)
    else:
        contract = json.loads(args.target_contract.read_text())
        eos_ids = set(contract["target"]["tokens"]["generation_eos_token_id"])
        cases = greedy_cases(args.captures, eos_ids)
        if len(cases) != 28 * 32:
            raise ValueError("unexpected source prompt coverage")
        rows = greedy_replay(args.shape, cases, aggregate)
    write_json(args.output, rows)


if __name__ == "__main__":
    main()
