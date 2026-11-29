"""Plot the measured Chonk mask bracket and fixed-memory verifier comparison."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("new_png", type=Path)
    args = parser.parse_args()
    base, match = (json.loads(p.read_text()) for p in (args.baseline, args.replay))
    if base["mode"] != "baseline" or match["mode"] != "replay":
        raise ValueError("expected baseline followed by replay deployment")
    setup = [
        (
            base,
            [("plain", "Plain"), ("dspark-k3", "DSpark k=3")],
            "Matched plain and DSpark deployments",
            ["1-on", "2-off", "3-on"],
        ),
        (
            match,
            [("snapshot", "Snapshots"), ("recover", "Compact replay")],
            "Matched KDA kernel at a fixed cache limit",
            ["1-on", "2-on"],
        ),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.9), sharex=True, layout="constrained")
    fig.suptitle(
        "Time to complete one 256-request Chonk v0.2 rollout group",
        x=0.02,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    all_values = []
    for ax, (report, rows, title, names) in zip(axes, setup, strict=True):
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=4)
        ax.set_yticks([1, 0], [label for _, label in rows])
        for i, (arm, _) in enumerate(rows):
            for j, name in enumerate(names):
                cell = report["deployments"][arm]["cells"][name]
                if not cell.get("passed"):
                    continue
                value = cell["group_s"]
                color = "#145d64" if cell["mask"] == "on" else "#a25026"
                marker = "o" if cell["mask"] == "on" else "s"
                yy = (1 - i) + (0.16 - j * 0.16) if len(names) == 3 else (1 - i) + (0.10 - j * 0.20)
                ax.scatter(value, yy, s=62, marker=marker, color=color, zorder=3)
                ax.annotate(
                    f"{value:.1f}",
                    (value, yy),
                    xytext=(7, 0),
                    textcoords="offset points",
                    va="center",
                    color=color,
                    fontsize=9,
                )
                all_values.append(value)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.45, 1.45)
    if not all_values:
        raise ValueError("no complete gated cells")
    axes[-1].set(xlim=(0, 1.13 * max(all_values)), xlabel="Group completion time (s)")
    axes[0].legend(
        handles=[
            Line2D([], [], marker="o", color="#145d64", lw=0, label="Mask on"),
            Line2D([], [], marker="s", color="#a25026", lw=0, label="Mask off"),
        ],
        loc="upper right",
        frameon=False,
        ncol=2,
        fontsize=9,
    )
    greedy = match.get("greedy", {}).get("passed")
    footer = (
        "T = 1, identical prompts and seeds. Each mark is one completed round. "
        "Sampled output lengths can change.\n"
    )
    if greedy is True:
        footer += "The short greedy comparison passed."
    elif greedy is False:
        footer += "The short greedy comparison diverged. The verifier timings are diagnostic."
    else:
        footer += "The short greedy comparison is incomplete."
    fig.text(0.03, -0.025, footer, fontsize=9, color="#414b52")
    with args.new_png.open("xb") as f:
        fig.savefig(f, format="png", dpi=170, bbox_inches="tight", pad_inches=0.15)


if __name__ == "__main__":
    main()
