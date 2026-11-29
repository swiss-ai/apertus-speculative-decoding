"""Plot within-arm Chonk sensitivity to reducing every request's client TTFT."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ARMS = [
    ("quarter", "Quarter-set v0.2 drafter", "#0e7169"),
    ("full", "Full-set v0.2 drafter", "#315e91"),
    ("stale", "Older v0.1 drafter", "#a14f29"),
    ("plain", "Plain decoding", "#636672"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings_csv", type=Path)
    parser.add_argument("new_figure", type=Path)
    args = parser.parse_args()
    with args.timings_csv.open() as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(8.0, 4.8), layout="constrained")
    fractions = np.linspace(0, 1, 501)
    for arm, label, color in ARMS:
        records = [r for r in rows if r["arm"] == arm]
        ends = np.array([float(r["end_s"]) + float(r["close_s"]) for r in records])
        waits = np.array([float(r["ttft_s"]) for r in records])
        projected = (ends[:, None] - waits[:, None] * fractions).max(axis=0)
        ax.plot(100 * fractions, 100 * (1 - projected / ends.max()), lw=2.8,
                label=label, color=color)
    ax.set(xlabel="Reduction in every request’s time to first token (%)",
           ylabel="Reduction in slowest round time (%)", xlim=(0, 100), ylim=(0, None))
    ax.set_title("How earlier first tokens would change Chonk rollout time",
                 loc="left", fontweight="bold", pad=12)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", frameon=False)
    fig.text(0.04, -0.02, "SFT v0.2  ·  8 rounds × 256 requests per arm  ·  "
             "Dispatch times and post-first-token generation held fixed", fontsize=9)
    with args.new_figure.open("xb") as f:
        fig.savefig(f, format="png", dpi=180, bbox_inches="tight", pad_inches=0.12)


if __name__ == "__main__":
    main()
