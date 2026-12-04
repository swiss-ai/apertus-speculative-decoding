"""Plot fixed-budget rank load or held-out acceptance headroom from the MoE replay."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SLICES = {
    "ds-coding": "DeepSeek-V4-Flash · coding",
    "ds-math": "DeepSeek-V4-Flash · math",
    "qwen-he": "Qwen3.6-35B-A3B · HumanEval",
}


def plot(summary, output):
    data = json.loads(summary.read_text())["slices"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.45), sharey=True, sharex=True)
    indices = np.arange(len(SLICES))[::-1]
    for ax, (placement, title) in zip(
        axes,
        (
            ("contiguous", "Contiguous expert placement"),
            ("round_robin", "Round-robin expert placement"),
        ),
        strict=True,
    ):
        for method, label, offset, color in (
            ("causal", "Previous anchor", 0.10, "#16659b"),
            ("oracle", "Best matched swap in hindsight", -0.10, "#c46c28"),
        ):
            values = []
            for name in SLICES:
                totals = data[name]["totals"]
                base = totals[placement + "_baseline_load"]
                values.append(100 * (1 - totals[f"{placement}_{method}_load"] / base))
            ax.scatter(values, indices + offset, color=color, s=52, label=label, zorder=3)
        ax.axvline(0, color="#62676c", linewidth=1)
        ax.grid(axis="x", color="#dadee1", linewidth=0.75)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(-0.5, len(SLICES) - 0.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(indices, SLICES.values())
    fig.suptitle("Can a prefix swap reduce the busiest rank’s assignments?", fontsize=14, x=0.55)
    fig.supxlabel("Reduction from the confidence-only allocation (%)", fontsize=10, y=0.17)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="lower center", frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.29, right=0.97, top=0.76, bottom=0.32, wspace=0.14)
    if output.exists():
        raise FileExistsError(output)
    fig.savefig(output, dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def acceptance_plot(summary, output):
    data = json.loads(summary.read_text())["slices"]
    fig, ax = plt.subplots(figsize=(8.1, 3.9))
    indices = np.arange(len(SLICES))[::-1]
    for name, y in zip(SLICES, indices, strict=True):
        row = data[name]["held_out"]
        gains = [100 * (row[key] / row["confidence"] - 1) for key in ("calibrated", "oracle")]
        ax.plot(gains, [y, y], color="#bcc5cb", linewidth=1.5)
        for value, color, label in zip(
            gains,
            ("#16659b", "#c46c28"),
            ("Held-out calibration", "Perfect acceptance knowledge"),
            strict=True,
        ):
            ax.scatter(
                value, y, color=color, s=62, zorder=3, label=label if y == indices[0] else None
            )
            ax.annotate(
                f"{value:+.2f}%",
                (value, y),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=color,
            )
    ax.axvline(0, color="#62676c", linewidth=1)
    ax.axvline(5, color="#707981", linewidth=1, linestyle="--", label="5% replay threshold")
    ax.set_xlim(-0.55, 5.95)
    ax.set_ylim(-0.35, len(SLICES) - 0.42)
    ax.set_yticks(indices, SLICES.values())
    ax.grid(axis="x", color="#dadee1", linewidth=0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Change in committed tokens versus draft-confidence ranking (%)")
    fig.suptitle("How much can better acceptance estimates recover?", fontsize=14, x=0.53)
    fig.legend(loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.subplots_adjust(left=0.30, bottom=0.25, right=0.98, top=0.84)
    if output.exists():
        raise FileExistsError(output)
    fig.savefig(output, dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output_png", type=Path)
    parser.add_argument("--acceptance", action="store_true")
    args = parser.parse_args()
    draw = acceptance_plot if args.acceptance else plot
    draw(args.summary, args.output_png)
