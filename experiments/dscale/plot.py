"""Plot held-out draft retention from the two shareable comparison files."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("four_b", type=Path)
    p.add_argument("eight_b", type=Path)
    p.add_argument("chart", type=Path)
    args = p.parse_args()
    policies = [
        ("seed", "DScale seed"),
        ("uniform", "Uniform"),
        ("dcut_at_8", "D-cut ranking"),
        ("dvl", "DScale allocation"),
        ("ranked", "Score-optimal"),
        ("oracle", "Oracle"),
    ]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.8, 4.4), layout="constrained")
    y = np.arange(len(policies))
    for ax, path, model in zip(axes, (args.four_b, args.eight_b), ("4B", "8B"), strict=True):
        data = json.loads(path.read_text())["holdout"]["pooled"]["policies"]
        values = [100 * data[key]["retention"] for key, _ in policies]
        colors = ["#a1aab2", "#a1aab2", "#39708c", "#195641", "#39708c", "#7d6443"]
        bars = ax.barh(y, values, height=0.55, color=colors)
        ax.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
        ax.set(xlim=(0, 110), xticks=[0, 25, 50, 75, 100], xlabel="Accepted drafts retained (%)")
        ax.set_yticks(y, [label for _, label in policies])
        ax.axhline(0.5, color="0.8", lw=0.8)
        seed_slots = data["seed"]["slots_per_request"]
        ax.set_title(
            f"Qwen3-{model}    Seed {seed_slots:.1f} slots · others 8", loc="left", fontsize=10
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.17)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Full-width draft retention on held-out GSM8K and HumanEval prompts",
        weight="bold",
        fontsize=13,
    )
    fig.savefig(args.chart, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
