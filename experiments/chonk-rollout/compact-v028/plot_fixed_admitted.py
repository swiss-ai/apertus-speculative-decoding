"""Plot paired group durations for matched Chonk input lengths and admission."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("summary", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = json.loads(args.summary.read_text())["matched"]
    loads = sorted(map(int, raw))
    fig, (timing, delta) = plt.subplots(
        2, 1, figsize=(7.4, 6.3), height_ratios=(1.55, 1), sharex=True, layout="constrained"
    )
    colors = {"snapshot": "#305C89", "compact": "#B55A31"}
    for arm, color in colors.items():
        offsets = (-0.15, -0.07) if arm == "snapshot" else (0.07, 0.15)
        for rep, point in enumerate(("o", "s")):
            values = [raw[str(n)][rep][arm + "_s"] for n in loads]
            timing.plot(
                [i + offsets[rep] for i in range(len(loads))],
                values,
                marker=point,
                color=color,
                alpha=(1 if rep == 0 else 0.65),
                linewidth=1.2,
                label=f"{arm.title()} · repeat {rep + 1}",
            )
    timing.set(
        ylabel="Time to last response (s)",
        title="Chonk execution at matched batch and output length",
    )
    timing.set_ylim(bottom=0)
    timing.legend(ncols=2, frameon=False, fontsize=9)
    for rep, point in enumerate(("o", "s")):
        vals = [raw[str(n)][rep]["compact_time_reduction"] for n in loads]
        x = [i + (-0.055 if rep == 0 else 0.055) for i in range(len(loads))]
        delta.scatter(x, vals, s=38, color="#345D53", marker=point, label=f"Repeat {rep + 1}")
    delta.axhline(0, color="#444", linewidth=0.8)
    delta.set(
        xticks=list(range(len(loads))),
        xticklabels=loads,
        xlabel="Concurrent requests per GPU",
        ylabel="Time saved by compact",
    )
    delta.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for ax in (timing, delta):
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output, dpi=180)
