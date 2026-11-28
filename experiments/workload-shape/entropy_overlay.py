"""Compare target entropy on the three completed runs using the same prompt IDs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = {
    "Apertus 1.5 8B": "8b/workload-shape/full-20261122-4004306",
    "Qwen3-8B": "qwen3-8b/workload-shape/full-20261127-4052231",
    "Qwen3-4B": "qwen3-4b/workload-shape/full-20261127-4052179",
}
LOW_RESOURCE = {"lang-swa", "lang-amh", "lang-yor"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7), sharey="row")
    report = {}
    common_ids = None
    for (model, rel), color in zip(RUNS.items(), ("#255781", "#008266", "#bb5024"), strict=True):
        root = args.results / rel
        rows = list(csv.DictReader((root / "sequences.csv").open()))
        agg = json.loads((root / "aggregate.json").read_text())
        ids = {(r["workload"], r["seq"]) for r in rows}
        if len(rows) != 896 or len(ids) != 896 or common_ids is not None and ids != common_ids:
            raise ValueError(f"unmatched prompt IDs in {model}")
        common_ids = ids
        workloads = agg["workloads"]
        if set(w for w, _ in ids) != workloads.keys() or any(
            sum(work == w for work, _ in ids) != 32 for w in workloads
        ):
            raise ValueError(f"slice mismatch in {model}")
        if agg["entropy_edges"] != [0, 0.05, 0.2, 0.5, 1, 2]:
            raise ValueError(f"unexpected entropy bins for {model}")
        report[model] = {
            "source": rel,
            "inputs": {
                f: hashlib.sha256((root / f).read_bytes()).hexdigest()
                for f in ("aggregate.json", "sequences.csv")
            },
        }
        for col, (label, exclude) in enumerate(
            (("All 28 slices", set()), ("25 slices", LOW_RESOURCE))
        ):
            retained = [r for r in rows if r["workload"] not in exclude]
            means = sorted(float(r["target_ent_mean"]) for r in retained)
            axes[0, col].step(
                [means[0], *means],
                np.arange(len(means) + 1) / len(means),
                where="post",
                color=color,
                label=model,
            )
            counts = np.sum(
                [
                    stats["target_entropy_hist"]
                    for w, stats in workloads.items()
                    if w not in exclude
                ],
                axis=0,
            )
            cumulative = np.cumsum(counts) / sum(counts)
            # Cumulative probabilities are exact only at the recorded bin boundaries.
            axes[1, col].plot(range(5), cumulative[:-1], marker="o", color=color, label=model)
            report[model][label] = {
                "prompts": len(means),
                "median_prompt_entropy": np.median(means),
                "token_entropy_bins": counts.tolist(),
                "fraction_tokens_below_0.05": cumulative[0],
            }
    for col, title in enumerate(
        ("All 896 prompts", "Excluding Swahili, Amharic and Yoruba (800 prompts)")
    ):
        axes[0, col].set_title(title, fontsize=11)
        axes[0, col].set_xlabel("Mean entropy of a continuation (nats)")
        axes[1, col].set_xlabel("Token entropy cutoff (nats)")
        axes[1, col].set_xticks(range(5), ["0.05", "0.2", "0.5", "1", "2"])
    axes[0, 0].set_ylabel("Fraction of prompts at or below")
    axes[1, 0].set_ylabel("Fraction of generated tokens below cutoff")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.set_ylim(0, 1.02)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(args.output / "target-entropy.png", dpi=170)
    (args.output / "entropy.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
