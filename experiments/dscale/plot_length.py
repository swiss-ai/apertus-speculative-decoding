"""Render the two accepted-length study figures from shareable numerical summaries."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

NAMES = {
    "empirical": "Empirical depth frequency",
    "dcut": "Draft confidence (D-cut)",
    "calibrated_confidence": "Calibrated confidence",
    "archived_dscale": "Archived DScale",
    "dscale": "DScale MLP",
    "dscale_stats": "DScale MLP + statistics",
    "gru": "GRU",
    "gru_stats": "GRU + statistics",
    "oracle": "Hindsight oracle",
    "uniform": "Uniform",
    "dscale_algorithm1": "DScale Algorithm 1",
}
STYLE = {
    "uniform": ("#63666A", ":"),
    "empirical": ("#986F4F", "--"),
    "calibrated_confidence": ("#C25F81", "-."),
    "archived_dscale": ("#705494", "--"),
    "dscale": ("#9A68B6", ":"),
    "dscale_stats": ("#75579F", "-."),
    "gru": ("#41888C", "--"),
    "gru_stats": ("#178278", "-."),
    "dscale_algorithm1": ("#546292", ":"),
    "dcut": ("#C96918", "-"),
    "oracle": ("#151D28", "--"),
}
CELLS = [
    ("math-gsm8k", "GSM8K", "#B9611B", "s"),
    ("probe-humaneval", "HumanEval", "#2E86A1", "^"),
    ("pooled", "Pooled", "#19293C", "o"),
]


def decorate(ax, axis):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#AAB2BA")
    ax.tick_params(length=3, color="#82909B")
    ax.grid(axis=axis, color="#D6DDE1", linewidth=0.65)
    ax.set_axisbelow(True)


def header(fig, stage, name, note):
    fig.text(0.03, 0.975, f"{stage}  ·  {name}", size=19, va="top", weight="bold")
    fig.text(0.03, 0.92, note, size=10.5, va="top", color="#405164")


def prediction(data, stage, out):
    names = [n for n in NAMES if n in data["4b"]["all"]["pooled"]["predictions"]]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.7), sharey=True)
    fig.subplots_adjust(left=0.19, right=0.98, top=0.79, bottom=0.14, wspace=0.12)
    header(
        fig,
        stage,
        "Can we predict the exact accepted length?",
        "Fraction of full-width request-steps with the correct count, before allocating slots.",
    )
    for ax, (model, report) in zip(axes, data.items(), strict=True):
        decorate(ax, "x")
        for j, (scope, _, color, marker) in enumerate(CELLS):
            rows = report["all"][scope]["predictions"]
            for i, name in enumerate(names):
                s = rows[name]["exact"]
                ypos = i + (j - 1) * 0.23
                ax.hlines(ypos, s["low"], s["high"], color=color, lw=1.6)
                ax.scatter(s["value"], ypos, color=color, marker=marker, s=26, zorder=3)
        steps = report["all"]["pooled"]["steps"]
        ax.set_title(f"Qwen3-{model.upper()}   ·   {steps:,} steps", weight="bold", fontsize=13)
        ax.set_xlim(-0.02, 1.03)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Exact accepted-length accuracy")
        ax.set_yticks(range(len(names)), [NAMES[n] for n in names])
    axes[0].invert_yaxis()
    handles = [Line2D([], [], marker=m, color=c, lw=1.5, label=w) for _, w, c, m in CELLS]
    fig.legend(
        handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.925), frameon=False, ncols=3
    )
    fig.text(
        0.03,
        0.039,
        "Bars show 95% prompt-bootstrap intervals. The oracle observes the full "
        "accepted prefix. MLP and GRU estimates average three seeds.",
        fontsize=9,
    )
    fig.savefig(out, dpi=175, facecolor="white")
    plt.close(fig)


def scheduling(data, stage, out):
    fig, axes = plt.subplots(
        2, 2, figsize=(13.4, 8.5), sharex=True, gridspec_kw={"height_ratios": [2.5, 1]}
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.24, hspace=0.13, wspace=0.18)
    header(
        fig,
        stage,
        "How many accepted drafts does each budget keep?",
        "Pooled GSM8K and HumanEval. Each active request receives one mandatory anchor.",
    )
    budgets = np.arange(1, 17)
    handles = {}
    for col, (model, report) in enumerate(data.items()):
        row = report["all"]["pooled"]
        policies = row["allocation"]
        top, bottom = axes[:, col]
        top.set_title(f"Qwen3-{model.upper()}", weight="bold", fontsize=13)
        reference = np.asarray(policies["dcut"]["retention"]["value"])
        selected = row["development_choice"]["method"]
        for name, (color, ls) in STYLE.items():
            values = np.asarray(policies[name]["retention"]["value"])
            thickness = 2.4 if name in (selected, "dcut") else 1.35
            (line,) = top.plot(budgets, values, color=color, ls=ls, lw=thickness, label=NAMES[name])
            handles[name] = line
            # Keep the fine-scale panel focused on the scored predictor comparison.
            if name in {
                selected,
                "dcut",
                "archived_dscale",
                "dscale",
                "dscale_stats",
                "gru",
                "gru_stats",
            }:
                bottom.plot(budgets, 100 * (values - reference), color=color, ls=ls, lw=thickness)
        for ax in (top, bottom):
            decorate(ax, "y")
            ax.axvline(8, lw=0.8, color="#B5BDC4", zorder=0)
            ax.set_xticks([1, 4, 8, 12, 16])
            ax.set_xlim(1, 16)
        top.set_ylim(-0.025, 1.04)
        top.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        top.set_ylabel("Accepted drafts retained")
        bottom.set_ylabel("vs. D-cut (pp)")
        bottom.set_xlabel("Verification slots per active request")
    fig.legend(
        handles=list(handles.values()),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        ncols=4,
        frameon=False,
        fontsize=9.5,
    )
    fig.text(
        0.03,
        0.033,
        "At width 1 only anchors are verified. At width 16 each policy recovers "
        "the full accepted prefix. The lower panels show retention differences in percentage "
        "points.",
        fontsize=9,
    )
    fig.savefig(out, dpi=175, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["Exploratory", "Confirmation"])
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = {m: json.loads((a.results / f"{m}.json").read_text()) for m in ("4b", "8b")}
    a.output.mkdir(parents=True, exist_ok=True)
    for name, draw in (("prediction", prediction), ("retention", scheduling)):
        path = a.output / f"{a.stage.lower()}-{name}.png"
        if path.exists():
            raise FileExistsError(path)
        draw(data, a.stage, path)


if __name__ == "__main__":
    main()
