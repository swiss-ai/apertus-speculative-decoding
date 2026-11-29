"""Summarize first sampled tokens without exporting tokens or prompt identities."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

CELLS = {
    "snapshot_1": (4065749, "snapshot", "1-on"),
    "snapshot_2": (4065749, "snapshot", "2-on"),
    "compact_1": (4065749, "recover", "1-on"),
    "compact_2": (4065749, "recover", "2-on"),
    "plain_v2_1": (4065679, "plain-v2", "1-on"),
    "plain_v2_2": (4065679, "plain-v2", "3-on"),
    "snapshot_v2": (4065679, "dspark-k3", "1-on"),
}
AGGREGATES = {
    4065749: "fixed-same-node-4065749.json",
    4065679: "v2-runner-control-4065679.json",
}
PAIRS = {
    "matched_snapshot_compact": [
        ("snapshot_1", "compact_1"),
        ("snapshot_2", "compact_2"),
        ("snapshot_1", "compact_2"),
        ("snapshot_2", "compact_1"),
    ],
    "same_backend_repeats": [
        ("snapshot_1", "snapshot_2"),
        ("compact_1", "compact_2"),
    ],
    "runner_control_separate_deployment": [
        ("plain_v2_1", "plain_v2_2"),
        ("plain_v2_1", "snapshot_v2"),
        ("plain_v2_2", "snapshot_v2"),
    ],
}
N = 16
CAP = 64


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def load_cell(root, pins, job, arm, name):
    run = root / f"run-{job}"
    directory = run / arm / name
    recorded = pins["deployments"][arm]["cells"][name]
    hashes = {}
    for filename in ("requests.jsonl", "metadata.json", "summary.json", "probes.json"):
        hashes[filename] = sha256(directory / filename)
        check(hashes[filename] == recorded["files"][filename], "serving artifact hash mismatch")
    meta = read(directory / "metadata.json")
    summary = read(directory / "summary.json")
    check(recorded["passed"] and read(directory / "probes.json")["passed"], "canary failed")
    check(summary["passed"] and summary["n_ok"] == N * N, "incomplete cell")
    check(len(meta["prompts"]) == len(set(meta["prompts"])) == N, "unexpected group")
    check(meta["samples"] == N and meta["round"] == 6 and meta["mask"] == "on", "wrong workload")
    check(meta["temperature"] == meta["top_p"] == 1.0, "sampling mismatch")
    check(sha256(run / "prompts.json") == meta["prompts_sha256"], "prompt manifest mismatch")
    expected = {(p, i) for p in meta["prompts"] for i in range(N)}
    sequences = {}
    with (directory / "requests.jsonl").open() as rows:
        for line in rows:
            row = json.loads(line)
            p, i = row["prompt_idx"], row["sample"]
            key = (p, i)
            check(key in expected and key not in sequences, "invalid request key")
            check(row["seed"] == meta["seed_base"] + p * N + i, "seed mismatch")
            ids = row["output_ids"]
            check(
                row["round"] == 6
                and row["error"] is None
                and len(ids) == row["completion_tokens"]
                and ids
                and all(type(t) is int for t in ids[:CAP])
                and row["forbidden_count"] == 0,
                "invalid sampled output",
            )
            sequences[key] = ids[:CAP]
    first = {key: ids[0] for key, ids in sequences.items()}
    check(set(first) == expected, "missing records")
    single = sum(len({first[p, i] for i in range(N)}) == 1 for p in meta["prompts"])
    return sequences, {
        "serving_job": job,
        "arm": arm,
        "cell": name,
        "files_sha256": hashes,
        "prompts_sha256": meta["prompts_sha256"],
        "tokenizer_sha256": meta["tokenizer_sha256"],
        "input_identity_sha256": recorded["input_identity"],
        "requests": len(first),
        "prompts_with_one_observed_first_token": single,
        "distinct_first_tokens_across_group": len(set(first.values())),
    }


def compare(left, right):
    check(left.keys() == right.keys(), "different requests")
    prompts = {p for p, _ in left}
    distances = []
    for p in prompts:
        a = Counter(left[p, i] for i in range(N))
        b = Counter(right[p, i] for i in range(N))
        distances.append(sum(abs(a[t] - b[t]) for t in a.keys() | b.keys()))
    denominator = 2 * N * len(prompts)
    same = sum(token == right[key] for key, token in left.items())
    return {
        "sum_absolute_first_token_count_differences": sum(distances),
        "twice_draws_across_prompts": denominator,
        "mean_empirical_prompt_tv": sum(distances) / denominator,
        "matched_seed_agreements": same,
        "paired_requests": len(left),
        "paired_seed_agreement_fraction": same / len(left),
    }


def compare_positions(sequences, positions):
    tokens = {
        label: {key: ids[positions[key[0]]] for key, ids in rows.items() if key[0] in positions}
        for label, rows in sequences.items()
    }
    comparisons = {}
    if positions:
        for family, pairs in PAIRS.items():
            comparisons[family] = []
            for a, b in pairs:
                values = compare(tokens[a], tokens[b])
                values["sum_absolute_token_count_differences"] = values.pop(
                    "sum_absolute_first_token_count_differences"
                )
                comparisons[family].append({"left": a, "right": b, **values})
    return {
        "prompts_measured": len(positions),
        "paired_rows_per_comparison": len(positions) * N,
        "comparisons": comparisons,
    }


def shared_prefix(sequences):
    """Every sampled decision in a comparison must follow identical tokens for that prompt."""
    common_keys = next(iter(sequences.values())).keys()
    check(all(rows.keys() == common_keys for rows in sequences.values()), "different request keys")
    prompts = {p for p, _ in common_keys}
    second, varying = {}, {}
    shorter = capped = 0
    for p in prompts:
        trajectories = [rows[p, i] for rows in sequences.values() for i in range(N)]
        check(len({ids[0] for ids in trajectories}) == 1, "no common first token for prompt")
        available = min(map(len, trajectories))
        if available >= 2:
            second[p] = 1
        for pos in range(min(CAP, available)):
            if len({ids[pos] for ids in trajectories}) > 1:
                varying[p] = pos
                break
        else:
            if available < CAP:
                shorter += 1
            else:
                capped += 1
    return {
        "position_cap_one_based": CAP,
        "trajectories_per_prompt": len(sequences) * N,
        "prompts_with_shared_first_token": len(prompts),
        "distinct_first_tokens_across_entire_study": len(
            {ids[0] for rows in sequences.values() for ids in rows.values()}
        ),
        "second_position": compare_positions(sequences, second),
        "data_dependent_first_varying_position": {
            "position_counts_one_based": dict(
                sorted(Counter(i + 1 for i in varying.values()).items())
            ),
            "prompt_count_ended_before_observed_variation": shorter,
            "prompt_count_no_variation_through_cap": capped,
            **compare_positions(sequences, varying),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("published_summaries", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--common-prefix", action="store_true")
    args = parser.parse_args()
    pins = {j: read(args.published_summaries / f) for j, f in AGGREGATES.items()}
    summaries = {f: sha256(args.published_summaries / f) for f in AGGREGATES.values()}
    sequences, receipts = {}, {}
    for label, (job, arm, name) in CELLS.items():
        sequences[label], receipts[label] = load_cell(args.run_root, pins[job], job, arm, name)
    check(len({r["input_identity_sha256"] for r in receipts.values()}) == 1, "input mismatch")
    request_tokens = {
        label: {key: ids[0] for key, ids in rows.items()} for label, rows in sequences.items()
    }
    comparisons = {
        family: [
            {"left": a, "right": b, **compare(request_tokens[a], request_tokens[b])}
            for a, b in pairs
        ]
        for family, pairs in PAIRS.items()
    }
    result = {
        "round": 6,
        "prompt_count": N,
        "draws_per_prompt_per_cell": N,
        "sampled_position_one_based": 1,
        "source_aggregates_sha256": summaries,
        "cells": receipts,
        "comparisons": comparisons,
    }
    if args.common_prefix:
        result["common_prefix_comparisons"] = shared_prefix(sequences)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
