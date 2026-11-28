"""Summarize fixed-batch operator timings without converting them into rollout speedups."""

import argparse
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from apertus_bench.gpu_metrics import load_per_second

TARGETS = ("chonk-tp1", "kimi-k3-tp8")
BATCHES = (1, 8, 32, 53)
KS = (3, 4, 5, 7)
POSITIONS = ("zero", "partial", "full")
METRICS = ("DRAM Read Bandwidth", "DRAM Write Bandwidth", "Tensor Active")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    ratios = defaultdict(list)
    rows = []
    for run in args.runs:
        csv = run / "gpu-metrics" / "per-second.csv.gz"
        counters = load_per_second(csv) if csv.exists() else {}
        seen = set()
        for file in sorted(run.glob("k*.jsonl")):
            facts, *cells = map(json.loads, file.read_text().splitlines())
            for cell in cells:
                k, batch, accepted = (cell[key] for key in ("k", "batch", "accepted_drafts"))
                pos = {0: "zero", k // 2: "partial", k: "full"}[accepted]
                key = cell["geometry"], pos, k, batch
                if key in seen:
                    raise ValueError(f"duplicate timing: {key}")
                seen.add(key)
                ms = {name: statistics.median(v) for name, v in cell["ms"].items()}
                ratio = ms["compact_total"] / ms["snapshot_verify"]
                ratios[key].append(ratio)
                record = dict(
                    job=facts["job"],
                    geometry=key[0],
                    prefix=pos,
                    accepted=accepted,
                    batch=batch,
                    k=k,
                    median_ms=ms,
                    compact_over_snapshot=ratio,
                    max_state_error=cell["max_state_error"],
                )
                for mode, (start, end) in cell.get("counter_windows", {}).items():
                    gpu = counters.get(facts["gpu_index"], {})
                    whole = [gpu[s] for s in range(math.ceil(start), int(end)) if s in gpu]
                    record[mode + "_counters"] = dict(
                        seconds=len(whole),
                        percent_of_peak={
                            metric: statistics.mean(v[metric + " [Throughput %]"] for v in whole)
                            for metric in METRICS
                        }
                        if whole
                        else {},
                    )
                rows.append(record)
        if seen != set(itertools.product(TARGETS, POSITIONS, KS, BATCHES)):
            raise ValueError(f"incomplete grid: {run}")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "timings.json").write_text(json.dumps(rows, indent=2) + "\n")
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.5), layout="constrained")
    log_bound = max(abs(np.log2(statistics.median(v))) for v in ratios.values())
    norm = TwoSlopeNorm(vmin=-log_bound, vcenter=0, vmax=log_bound)
    for r, target in enumerate(TARGETS):
        for col, prefix in enumerate(POSITIONS):
            values = np.array(
                [[statistics.median(ratios[target, prefix, k, b]) for b in BATCHES] for k in KS]
            )
            ax = axes[r, col]
            im = ax.imshow(np.log2(values), norm=norm, cmap="PuOr", aspect="auto")
            for (y, x), number in np.ndenumerate(values):
                ax.text(
                    x,
                    y,
                    f"{number:.2f}",
                    ha="center",
                    va="center",
                    color="white" if abs(np.log2(number)) > 0.62 * log_bound else "#181818",
                )
            ax.set_xticks(range(4), BATCHES)
            ax.set_yticks(range(4), KS)
            ax.set_xlabel("Active sequences")
            if not col:
                ax.set_ylabel(f"{target}\nDraft length k")
            if not r:
                ax.set_title(f"{prefix.capitalize()} draft acceptance")
    fig.suptitle(
        "Compact verify + commit time / snapshot verify time\n"
        "Above 1 favors snapshots at equal admitted batch"
    )
    bar = fig.colorbar(im, ax=axes, shrink=0.75)
    ticks = [n for n in (0.5, 0.75, 1, 1.5, 2, 3) if abs(np.log2(n)) <= log_bound]
    bar.set_ticks(np.log2(ticks), labels=[f"{n:g}×" for n in ticks])
    fig.savefig(args.output / "recovery-cost.png", dpi=170)


if __name__ == "__main__":
    main()
