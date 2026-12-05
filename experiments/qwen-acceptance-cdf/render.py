"""Publish exact CDF values and per-workload figures from the two analysis outputs."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import accumulate
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

PALETTE = ("#005A91", "#B64700", "#177259")


def figure(path, workloads, cells, sampling, middle, middle_label):
    series = [
        (3, "served", "k=3 · served"),
        (5, middle, middle_label),
        (7, "served", "k=7 · served"),
    ]
    fig, axes = plt.subplots(7, 4, sharex=True, sharey=True, figsize=(13.8, 12.2))
    handles = []
    for i, (ax, workload) in enumerate(zip(axes.flat, workloads, strict=True)):
        for (k, source, label), color in zip(series, PALETTE, strict=True):
            cdf = cells[workload, sampling, k, source]["cdf"]
            style = "--" if k == 5 else "-"
            (line,) = ax.step(
                [-1, *range(k + 1)],
                [0, *cdf],
                where="post",
                color=color,
                ls=style,
                lw=1.7,
                label=label,
            )
            ax.plot(range(k + 1), cdf, ".", color=color, ms=3.0)
            if i == 0:
                handles.append(line)
        ax.set_title(workload, fontsize=10, loc="left", weight="bold", pad=3)
        ax.set_axisbelow(True)
        ax.grid(axis="both", color="#e4e8eb", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#a0aab2")
        ax.set(xlim=(-0.25, 7.25), ylim=(-0.03, 1.05), xticks=range(8), yticks=(0, 0.5, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="both", length=2, labelsize=8, colors="#364450")
    mode = "Greedy decoding" if sampling == "greedy" else "Temperature 1 decoding"
    fig.suptitle(
        "Qwen3-4B · accepted draft tokens by workload",
        x=0.09,
        y=0.975,
        ha="left",
        size=21,
        weight="bold",
    )
    fig.text(
        0.09,
        0.945,
        f"{mode} · Red Hat DSpark · 32 requests per workload and run",
        ha="left",
        fontsize=11,
        color="#364450",
    )
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.08, 0.935),
        ncols=3,
        frameon=False,
        fontsize=11,
    )
    fig.supxlabel("Accepted draft tokens (a)", fontsize=11, y=0.022)
    fig.supylabel("Share of draft steps with acceptance ≤ a", fontsize=11, x=0.024)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.875, bottom=0.055, hspace=0.47, wspace=0.16)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--served", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = json.loads(args.served.read_text()) + json.loads(args.replay.read_text())
    cells = {(r["workload"], r["sampling"], r["k"], r["source"]): r for r in rows}
    workloads = list(dict.fromkeys(r["workload"] for r in rows))
    if len(workloads) != 28 or len(cells) != len(rows) or len(rows) != 28 * 9:
        raise ValueError("unexpected workload/source coverage")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cdf.json").open("x") as file:
        json.dump(
            {
                "acceptance_count": "accepted draft tokens, excluding the anchor or verifier token",
                "cdf": "entry a is P(A <= a), a=0,...,k; denominator is steps",
                "cells": rows,
            },
            file,
            indent=2,
            allow_nan=False,
        )
        file.write("\n")
    with (args.output / "cdf.csv").open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "workload",
                "source",
                "sampling",
                "k",
                "requests",
                "steps",
                "short_steps",
                "accepted_drafts",
                "count",
                "cumulative_count",
                "cdf",
            ]
        )
        for r in rows:
            keys = ("workload", "source", "sampling", "k", "requests", "steps", "short_steps")
            prefix = [r[key] for key in keys]
            for a, (n, cumulative, p) in enumerate(
                zip(
                    r["counts"],
                    accumulate(r["counts"]),
                    r["cdf"],
                    strict=True,
                )
            ):
                writer.writerow([*prefix, a, n, cumulative, p])
    figure(
        args.output / "cdf-greedy.png",
        workloads,
        cells,
        "greedy",
        "greedy_trace_replay",
        "k=5 · greedy trace replay",
    )
    figure(
        args.output / "cdf-temperature-1.png",
        workloads,
        cells,
        "temperature_1",
        "same_k7_steps_clipped",
        "k=5 · capped k=7 serving steps",
    )


if __name__ == "__main__":
    main()
