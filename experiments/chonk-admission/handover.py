"""Plot the November 9 report's first-window admissions and final-request wait."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handover", type=Path, help="transcribed allocator.csv and handover.json")
    parser.add_argument("output", type=Path, help="new result directory")
    args = parser.parse_args()
    setup = json.loads((args.handover / "handover.json").read_text())
    with (args.handover / "allocator.csv").open() as source:
        rows = list(csv.DictReader(source))

    labels = []
    admitted = []
    waiting = []
    ratios = {}
    wait_bounds = []
    for row in rows:
        k = row["draft_length"]
        label = f"k={k}" if k else "Plain"
        labels.append(label)
        offered = int(row["offered_per_engine"])
        running = int(row["admitted_per_engine"])
        queued = int(row["waiting_per_engine"])
        if running + queued != offered or offered != setup["workload"]["offered_per_engine"]:
            raise ValueError(f"offer count mismatch for {label}")
        admitted.append(running)
        waiting.append(queued)
        if row["blocks_per_admitted_request"]:
            pool = int(row["blocks_per_engine"])
            ratios[k] = round(pool / float(row["blocks_per_admitted_request"]), 3)
        wait_bounds.append(
            (
                int(row["last_finisher_wait_s_min"]),
                int(row["last_finisher_wait_s_max"]),
                row["last_finisher_wait_upper_exclusive"] == "true",
            )
        )

    counts = setup["allocator"]["k3_preemptions_per_eight_rounds"]
    summary = {
        "source_pdf_sha256": setup["source"]["sha256"],
        "pool_divided_by_reported_blocks_per_admitted_request": ratios,
        "k3_prefix_off_preemption_reduction_fraction": (
            1 - counts["prefix_caching_off"] / counts["prefix_caching_on"]
        ),
    }
    fig, (capacity, delay) = plt.subplots(
        1, 2, figsize=(9.8, 3.8), sharey=True, layout="constrained"
    )
    positions = list(range(len(labels)))
    capacity.barh(positions, admitted, color="#206684", label="Admitted")
    capacity.barh(positions, waiting, left=admitted, color="#d8e2e7", label="Waiting")
    for i, (running, queued) in enumerate(zip(admitted, waiting, strict=True)):
        capacity.text(running / 2, i, str(running), va="center", ha="center", color="white")
        if queued:
            capacity.text(running + queued / 2, i, str(queued), va="center", ha="center")
    capacity.set(
        yticks=positions,
        yticklabels=labels,
        xticks=[0, 16, 32, 48, 64],
        xlabel="Requests per engine",
        title="First 10 seconds of a round",
    )
    capacity.invert_yaxis()
    capacity.legend(loc="upper left", bbox_to_anchor=(0, -0.17), ncols=2, frameon=False)
    for i, (lo, hi, exclusive) in enumerate(wait_bounds):
        if exclusive:
            delay.plot(hi, i, marker="<", color="#98520a")
            annotation = f"<{hi} s"
        else:
            delay.hlines(i, lo, hi, color="#98520a", linewidth=2)
            delay.scatter([lo, hi], [i, i], s=27, color="#98520a")
            annotation = f"{lo}–{hi} s" if lo != hi else f"{hi} s"
        delay.annotate(annotation, (hi, i), xytext=(7, 0), textcoords="offset points", va="center")
    delay.set(
        xlim=(-8, 306), xlabel="Reported wait (seconds)", title="Last finisher of slowest round"
    )
    for panel in (capacity, delay):
        panel.spines[["top", "right"]].set_visible(False)
        panel.set_axisbelow(True)
        panel.grid(axis="x", alpha=0.2)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig.savefig(args.output / "admission.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
