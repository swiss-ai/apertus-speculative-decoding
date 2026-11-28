"""Plot each recorded arm separately and check the raw metrics against saved cell summaries."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LOADS = (1, 8, 32, 64, 128, 256, 512)
METRICS = {
    "ttft": "Time to first token",
    "tpot": "Time per output token",
    "e2e": "End-to-end latency",
}
COLORS = {
    "plain": "#202b40",
    "dspark-k1": "#b35314",
    "dspark-k3": "#006b70",
    "dspark-k7": "#7046a0",
    "plain-again": "#888888",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("latencies", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    values = defaultdict(list)
    count = defaultdict(int)
    successes = defaultdict(int)
    with gzip.open(args.latencies, "rt") as file:
        for row in csv.DictReader(file):
            cell = row["arm"], int(row["concurrency"])
            count[cell] += 1
            if int(row["success"]):
                successes[cell] += 1
                for metric in METRICS:
                    value = row[metric + "_ms"]
                    if value:
                        values[*cell, metric].append(float(value))
    arms = json.loads((args.sweep / "sweep-status.json").read_text())
    if set(count) != {(arm, load) for arm in arms for load in LOADS}:
        raise ValueError("unexpected set of cells")
    for (arm, load), n in count.items():
        summary = json.loads(
            (args.sweep / arm / "opb" / "opb" / f"c{load}" / "summary.json").read_text()
        )
        if (n, successes[arm, load]) != (
            summary["requests"]["attempted"],
            summary["requests"]["successful"],
        ):
            raise ValueError(f"request count mismatch at {arm} c{load}")
        for metric in METRICS:
            series = values[arm, load, metric]
            stats = summary["latency_ms"][metric]
            if len(series) != stats["count"]:
                raise ValueError(f"{metric} count mismatch at {arm} c{load}")
            np.testing.assert_allclose(
                np.percentile(series, [50, 95, 99]), [stats["p50"], stats["p95"], stats["p99"]]
            )
    for metric, title in METRICS.items():
        fig, axes = plt.subplots(2, len(LOADS), figsize=(15.4, 5.0), sharex=True, sharey=True)
        for row, layout in enumerate(("colo", "pd")):
            for col, load in enumerate(LOADS):
                ax = axes[row, col]
                for variant, color in COLORS.items():
                    arm = f"{layout}-{variant}"
                    if arm not in arms:
                        continue
                    x = np.sort(values[arm, load, metric])
                    ax.step(
                        np.r_[x[0], x],
                        np.arange(len(x) + 1) / len(x),
                        where="post",
                        color=color,
                        linewidth=1.25,
                        linestyle="--" if variant == "plain-again" else "-",
                        label=variant.replace("dspark-", "DSpark ").replace(
                            "plain-again", "plain repeat"
                        ),
                    )
                ax.set_xscale("log")
                ax.grid(alpha=0.15)
                if row == 0:
                    ax.set_title(f"C = {load}")
                if col == 0:
                    ax.set_ylabel(("Colocated" if row == 0 else "P/D") + "\nFraction of requests")
        fig.suptitle(title)
        fig.supxlabel("Milliseconds (log scale)", y=0.105)
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False
        )
        fig.tight_layout(rect=(0, 0.16, 1, 0.99))
        fig.savefig(args.output / f"{metric}-cdf.png", dpi=155)
        plt.close(fig)
    print(
        f"{len(count)} cells, {sum(count.values())} attempts, {sum(successes.values())} successes"
    )


if __name__ == "__main__":
    main()
