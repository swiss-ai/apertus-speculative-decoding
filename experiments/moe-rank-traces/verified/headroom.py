"""Count exact acceptance headroom and test frozen confidence calibration on original cohorts."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from replay import column, file_sha, rank_prefixes, read_trace, require


def fit_calibration(survival, accepted):
    calibration = []
    for j, scores in enumerate(survival.T):
        counts = (accepted > j).astype(float)
        edges = np.unique(np.quantile(scores, np.arange(1, 10) / 10))
        bins = np.searchsorted(edges, scores, side="right")
        n = np.bincount(bins, minlength=len(edges) + 1)
        successes = np.bincount(bins, weights=counts, minlength=len(n))
        calibration.append((edges, (successes + 16 * counts.mean()) / (n + 16)))
    return calibration


def calibrate(survival, calibration):
    columns = []
    for col, (edges, values) in zip(survival.T, calibration, strict=True):
        columns.append(values[np.searchsorted(edges, col, side="right")])
    return np.minimum.accumulate(np.column_stack(columns), axis=1)


def committed(accepted, widths):
    return int(np.minimum(1 + accepted, widths).sum())


def counts_for_block(survival, accepted):
    n, depth = survival.shape
    average = (depth + 1) // 2
    budget = n * average
    full = int(n + accepted.sum())
    return {
        "blocks": 1,
        "requests": n,
        "slots": budget,
        "full": full,
        "uniform": committed(accepted, average),
        "confidence": committed(accepted, rank_prefixes(survival, budget)),
        # Assign one anchor to each request, then allocate slots to accepted prefixes
        # until either all accepted drafts are covered or the budget is exhausted.
        "oracle": min(full, budget),
    }


def compare(directory, spec, published_blocks):
    _, prob, accepted, _, groups, _ = read_trace(directory, spec)
    width = prob.shape[1] + 1
    prompts = column(
        pq.read_table(directory / "routing_meta.parquet", columns=["prompt_idx"]), "prompt_idx"
    )[::width]
    prompt_ids = np.unique(prompts)
    train_prompts, test_prompts = np.array_split(prompt_ids, 2)
    train = np.isin(prompts, train_prompts)
    survival = prob.cumprod(axis=1)
    calibration = fit_calibration(survival[train], accepted[train])
    all_counts, held_out = Counter(), Counter()
    evaluated_prompts = set()
    seen = set()
    with published_blocks.open() as stream:
        for row in csv.DictReader(stream):
            block = int(row["routing_block_idx"])
            require(block not in seen, "duplicate decision")
            seen.add(block)
            a, b = groups[block]
            scores, target = survival[a:b], accepted[a:b]
            counts = counts_for_block(scores, target)
            require(
                counts["confidence"] == int(row["committed"])
                and counts["slots"] == int(row["slots"]),
                "replay population or baseline changed",
            )
            all_counts.update(counts)
            if train[a:b].any():
                continue
            calibrated = calibrate(scores, calibration)
            held_out.update(
                counts
                | {"calibrated": committed(target, rank_prefixes(calibrated, counts["slots"]))}
            )
            evaluated_prompts.update(prompts[a:b].tolist())
    require(len(seen) == min(len(groups), 1500) and held_out["blocks"] > 0, "incomplete comparison")
    return {
        "source_block_table_sha256": file_sha(published_blocks),
        "all_sampled": dict(all_counts),
        "held_out": dict(held_out),
        "train_prompts": len(train_prompts),
        "train_rounds": int(train.sum()),
        "test_prompts_available": len(test_prompts),
        "test_prompts_in_retained_blocks": len(evaluated_prompts),
        "first_test_prompt_id": int(test_prompts[0]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("published_blocks_dir", type=Path)
    parser.add_argument("new_output_json", type=Path)
    args = parser.parse_args()
    path = Path(__file__).with_name("inputs.json")
    manifest = json.loads(path.read_text())
    result = {"input_manifest_sha256": file_sha(path), "slices": {}}
    for name, spec in manifest["slices"].items():
        result["slices"][name] = compare(
            args.input_root / spec["path"], spec, args.published_blocks_dir / f"{name}-blocks.csv"
        )
    with args.new_output_json.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
