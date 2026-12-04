"""Reconstruct the paper's descriptive gap correlation and uniform widths on held-out steps."""

import argparse
import json
from pathlib import Path

import numpy as np

WIDTH = 16


def average_ranks(values):
    """Zero-based average ranks including ties, equivalent to rankdata minus one."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - 0.5 * (counts + 1))[inverse]


def summarize(labels, gaps):
    r_y, r_x = average_ranks(labels), average_ranks(gaps)
    rho = np.corrcoef(r_y, r_x)[0, 1] if r_y.std() and r_x.std() else None
    return {
        "steps": len(labels),
        "mean_full_width_progress": float(1 + labels.mean()),
        "prefix_length_histogram_0_to_15": np.bincount(labels, minlength=WIDTH).tolist(),
        "spearman_mean_gap_vs_prefix": None if rho is None else float(rho),
        "uniform_committed_per_step": {
            str(w): float(1 + np.minimum(labels, w - 1).mean()) for w in range(4, 17, 2)
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="target output directory from run.sh")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    groups = {}
    all_y, all_gaps = [], []
    split = json.loads((args.root / "prompt-split.json").read_text())
    for workload, partitions in split.items():
        y_rows, gap_rows = [], []
        for digest in partitions["test"]:
            with np.load(args.root / workload / f"trace-{digest}.npz") as trace:
                y = trace["labels"]
                if len(y):
                    y_rows.append(y)
                    gap = trace["features"][:, 1 : 15 * 18 : 18].mean(axis=1)
                    gap_rows.append(gap)
        groups[workload] = summarize(np.concatenate(y_rows), np.concatenate(gap_rows))
        all_y.extend(y_rows)
        all_gaps.extend(gap_rows)
    groups["pooled"] = summarize(np.concatenate(all_y), np.concatenate(all_gaps))
    with args.output.open("x") as out:
        json.dump(groups, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
