"""Show paired completion times and the measured answer differences for Chonk replay."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def load(path):
    return json.loads(path.read_text())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("timings", type=Path)
    cli.add_argument("original_contrast", type=Path)
    cli.add_argument("replication_contrast", type=Path)
    cli.add_argument("png", type=Path)
    args = cli.parse_args()
    times = load(args.timings)
    cohorts = [load(args.original_contrast), load(args.replication_contrast)]
    if len(times) != 5 or [c["unique_prompts"] for c in cohorts] != [16, 48]:
        raise ValueError("expected two original repeats and three independent development groups")
    snap, compact = "#454c54", "#00776f"
    fig, (upper, lower) = plt.subplots(2, figsize=(9.4, 7.5), layout="constrained")
    fig.suptitle(
        "Chonk v0.2 at a fixed 16 GiB cache per GPU", fontsize=17, weight="bold", x=0.02, ha="left"
    )
    upper.set_title(
        "Time to finish a 256-request rollout group", loc="left", fontsize=12, weight="bold"
    )
    labels = []
    for i, row in enumerate(times):
        y = len(times) - 1 - i
        s, c = row["snapshot_s"], row["compact_s"]
        labels.append(row["label"])
        upper.plot([s, c], [y, y], color="#b4c3c4", zorder=1, lw=2)
        points = sorted(((c, compact, "o"), (s, snap, "s")))
        for idx, (x, color, marker) in enumerate(points):
            offset, align = (-8, "right") if idx == 0 else (8, "left")
            upper.scatter(x, y, c=color, marker=marker, s=48, zorder=2)
            upper.annotate(
                f"{x:.1f}",
                (x, y),
                xytext=(offset, 0),
                textcoords="offset points",
                color=color,
                ha=align,
                va="center",
                fontsize=9,
            )
    upper.set_yticks(list(range(len(times) - 1, -1, -1)), labels)
    upper.set_xlabel("Group completion time (seconds)")
    upper.set_ylim(-0.55, len(times) - 0.25)
    xs = [row[k] for row in times for k in ("snapshot_s", "compact_s")]
    margin = max(25, (max(xs) - min(xs)) * 0.18)
    upper.set_xlim(min(xs) - margin, max(xs) + margin)
    upper.legend(
        handles=[
            Line2D([], [], color=compact, marker="o", lw=0, label="Compact replay"),
            Line2D([], [], color=snap, marker="s", lw=0, label="Snapshots"),
        ],
        loc="upper right",
        ncol=2,
        fontsize=9,
        frameon=False,
    )
    lower.set_title(
        "Correct-answer rate, compact minus snapshot", loc="left", fontsize=12, weight="bold"
    )
    lower.axvline(0, color="#8d969a", lw=1, ls="--")
    specs = [
        ("official_claim_shaped_correct", "Pinned claim reward", "#00776f", "o", 0.16),
        ("boxed_correct", "Last-box diagnostic", "#91552c", "s", -0.16),
    ]
    for i, cohort in enumerate(cohorts):
        for metric, _, color, marker, offset in specs:
            value = cohort["metrics"][metric]
            point = value["recover_minus_snapshot"] * 100
            lo, hi = [v * 100 for v in value["prompt_bootstrap_95pct"]]
            y = 1 - i + offset
            lower.hlines(y, lo, hi, color=color, lw=2)
            lower.plot([lo, hi], [y, y], marker="|", color=color, ms=9, lw=0)
            lower.scatter(point, y, c=color, marker=marker, s=42, zorder=3)
    lower.set_yticks([1, 0], ["Round 6\n16 prompts", "Rounds 0, 2, 4\n48 prompts"])
    lower.set_ylim(-0.55, 1.8)
    lower.set_xlabel("Percentage-point difference, with 95% paired prompt-bootstrap interval")
    lower.legend(
        handles=[
            Line2D([], [], color=color, marker=marker, lw=2, label=name)
            for _, name, color, marker, _ in specs
        ],
        loc="upper right",
        ncol=2,
        fontsize=9,
        frameon=False,
    )
    for ax in (upper, lower):
        ax.grid(axis="x", alpha=0.18)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    with args.png.open("xb") as f:
        fig.savefig(f, format="png", dpi=165, bbox_inches="tight", pad_inches=0.16)


if __name__ == "__main__":
    main()
