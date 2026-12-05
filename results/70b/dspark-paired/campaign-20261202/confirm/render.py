"""Rebuild the 70B decision record and figure from the shareable inputs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from apertus_bench.dspark_paired_decision import gate_index, summarize
from matplotlib.ticker import FuncFormatter


def chart(decision: dict, selected: dict[str, int], destination: Path) -> None:
    rows = sorted(
        decision["comparisons"], key=lambda row: (row["mode"] != "on", row["concurrency"])
    )
    fig, ax = plt.subplots(figsize=(10.8, 4.8), layout="constrained")
    ax.axvline(1.0, color="#5b6570", linewidth=1)
    ax.axvline(1.10, color="#5b6570", linewidth=1, linestyle="dotted")
    labels = []
    for index, row in enumerate(rows):
        load = row["concurrency"]
        mode = row["mode"]
        k = selected[f"think-off/{mode}/c{load}"]
        labels.append(f"Thinking {mode} · C={load} · k={k}")
        low, high = row["interval_95"]
        passed = row["verdict"] == "meets operating-point criteria"
        color = "#176b70" if passed else "#9b4728"
        ax.plot([low, high], [index, index], linewidth=2, color=color)
        ax.scatter(
            row["effects"], [index + offset for offset in (-0.1, -0.05, 0, 0.05, 0.1)],
            s=21, color=color, alpha=0.6,
        )
        ax.scatter(
            row["median"], index, marker="D", s=46, color=color, edgecolors="white",
            linewidths=0.6, zorder=4,
        )
        ax.annotate(
            f"{row['median']:.2f}×  [{low:.2f}, {high:.2f}]", (high, index), xytext=(9, 0),
            textcoords="offset points", va="center", color=color, fontsize=10,
        )

    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    xmax = max(row["interval_95"][1] for row in rows)
    ax.set_xlim(0.95, xmax + max(0.40, (xmax - 0.95) * 0.25))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    ax.set_xlabel("Output throughput relative to plain serving")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e7eaed", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    fig.suptitle("Apertus 1.5 70B · DSpark thinking-off-trained head", weight="bold", fontsize=16)
    ax.set_title("Greedy GSM8K and HumanEval on four GH200 GPUs", loc="left", fontsize=11, pad=12)
    fig.supxlabel(
        "Dots show five deployment blocks. Diamonds and lines show the median and 95% interval.\n"
        "Guides mark parity and the 1.10× thinking-on threshold. Rust rows did not meet all gates.",
        fontsize=9,
    )
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    campaign = args.archive / "campaign"
    report = json.loads((campaign / "confirmation-report.json").read_text())
    selected = json.loads((campaign / "selection.json").read_text())["selected"]
    gates = sorted((campaign / "confirm").glob("block-*/partition-*/correctness.json"))
    if report["size"] != "70b" or not report["complete"] or len(gates) != 5:
        parser.error("expected a complete 70B confirmation and all five correctness reports")
    decision = summarize(report, gate_index(gates))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "decisions.json").write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    chart(decision, selected, args.out / "dspark-70b-confirmation.png")


if __name__ == "__main__":
    main()
