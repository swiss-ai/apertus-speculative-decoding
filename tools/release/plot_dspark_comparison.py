"""Plot the matched-prompt comparison from the archived JSON, at C=1 and k=7."""

import json
import subprocess
from pathlib import Path
from statistics import geometric_mean

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[2]
REV = "5620595510bd2c9398c391bdd491ef8a05a1dd31"
SOURCE = "results/70b/task-speed/report-20261201/70b-vs-8b-same-prompts.json"


def main():
    raw = subprocess.check_output(["git", "show", f"{REV}:{SOURCE}"], cwd=ROOT)
    rows = json.loads(raw)["rows"]
    groups = [
        (None, "All slices"), ("id", "In distribution"), ("near-id", "Near distribution"),
        ("ood-task", "Out-of-distribution tasks"), ("ood-language", "Non-English languages"),
    ]
    colors = ["#0b6e78", "#a54716"]
    fig, ax = plt.subplots(figsize=(9, 4.7))
    fig.subplots_adjust(left=0.28, right=0.96, bottom=0.25, top=0.79)
    fig.text(0.04, 0.92, "Apertus 1.5 DSpark on matched prompts", weight="bold", size=18)
    fig.text(0.04, 0.85, "Thinking off   ·   1 concurrent request   ·   7 draft tokens", size=11)
    labels = []
    for index, (key, label) in enumerate(groups):
        subset = [r for r in rows if key is None or r["class"] == key]
        labels.append(f"{label} ({len(subset)})")
        values = [geometric_mean(r[f"{size}_k7"] for r in subset) for size in (8, 70)]
        ax.plot(values, [index, index], color="#abb3b6", lw=2, zorder=1)
        for value, color, align, dx in zip(values, colors, ["right", "left"], [-6, 6], strict=True):
            ax.scatter(value, index, s=70, c=color, zorder=2)
            ax.annotate(f"{value:.2f}×", (value, index), xytext=(dx, 0),
                        textcoords="offset points", va="center", ha=align, size=10, color=color)
    ax.set_yticks(range(len(groups)), labels)
    ax.set_ylim(len(groups) - 0.55, -0.55)
    ax.set_xlim(0.9, 4.6)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_xlabel("Output throughput relative to the same target served plain")
    ax.axvline(1, color="#7b8486", lw=1, ls="--")
    ax.grid(axis="x", alpha=0.15)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.text(0.04, 0.115, "● 8B · TP1", color=colors[0], weight="bold")
    fig.text(0.21, 0.115, "● 70B · TP4", color=colors[1], weight="bold")
    fig.text(0.04, 0.045, "8 prompts per slice. Geometric mean of slice speedups. "
             "8B used four blocks, 70B one deployment per arm.", size=9)
    fig.savefig(ROOT / "docs/release/dspark/matched-throughput.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
