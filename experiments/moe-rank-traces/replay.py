"""Compare expert union and hypothetical busiest-rank load on two held-out GLM trajectories."""

import argparse
import hashlib
import json
import platform
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow
import pyarrow.parquet as pq

FILES = {
    "corpus-12-typescript-migration-planner.parquet": (
        "79b09b191435bf1bcbca8cc8f7c597ac2ec1a7e443635fc94d704ad20caccc41"
    ),
    "corpus-13-go-fenced-leases.parquet": (
        "9b9394f70f6c214043d2d63611ab1f9918b54a0698bc42a8394f9b852aa51914"
    ),
}
WIDTHS = ((8, 8), (4, 12), (12, 4))
LAYERS, EXPERTS, RANKS = 75, 256, 8
SEED = 20261204


def load(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"unexpected input digest for {path.name}")
    cols = ["task_id", "split", "generated_position", "route_selected"]
    table = pq.read_table(path, columns=cols).combine_chunks()
    positions = table["generated_position"].to_numpy()
    if not np.all(np.diff(positions) == 1) or set(table["split"].to_pylist()) != {"test"}:
        raise ValueError("expected contiguous positions on the held-out split")
    task_ids = set(table["task_id"].to_pylist())
    if len(task_ids) != 1:
        raise ValueError("each source must describe one task")
    routes = table["route_selected"].chunk(0).flatten().flatten().to_numpy()
    routes = routes.reshape(len(table), LAYERS, 8)
    if routes.min() < 0 or routes.max() >= EXPERTS or np.any(np.diff(np.sort(routes), axis=2) == 0):
        raise ValueError("expected eight distinct valid expert IDs per token and layer")
    return task_ids.pop(), int(positions[0]), routes


def counts(rows, rank_map):
    assignments = rows.transpose(1, 0, 2).reshape(LAYERS, -1)
    ids = assignments + EXPERTS * np.arange(LAYERS)[:, None]
    union = int(np.count_nonzero(np.bincount(ids.ravel(), minlength=LAYERS * EXPERTS)))
    ranks = np.take_along_axis(rank_map, assignments, axis=1) + RANKS * np.arange(LAYERS)[:, None]
    loads = np.bincount(ranks.ravel(), minlength=LAYERS * RANKS).reshape(LAYERS, RANKS)
    return union, int(loads.max(axis=1).sum())


def examine(streams, placement):
    windows = []
    gaps = []
    totals = np.zeros(3, dtype=int)
    choices = np.zeros(len(WIDTHS), dtype=int)
    for anchor in range(16, min(map(len, streams)) - 12 + 1, 16):
        historical = []
        future = []
        for widths in WIDTHS:
            past = [a[anchor - w : anchor] for a, w in zip(streams, widths, strict=True)]
            after = [a[anchor : anchor + w] for a, w in zip(streams, widths, strict=True)]
            historical.append(counts(np.concatenate(past), placement)[1])
            future.append(counts(np.concatenate(after), placement))
        choice = int(np.argmin(historical))
        choices[choice] += 1
        peaks = [peak for _, peak in future]
        totals += (peaks[0], peaks[choice], min(peaks))
        for (union_a, peak_a), (union_b, peak_b) in combinations(future, 2):
            if 2 * abs(union_a - union_b) <= 0.005 * (union_a + union_b):
                gaps.append(200 * abs(peak_a - peak_b) / (peak_a + peak_b))
        windows.append({"offset": anchor, "past_peak": historical, "union_and_peak": future})
    baseline, causal, oracle = map(int, totals)
    return {
        "windows": len(windows),
        "comparable_pairs": len(gaps),
        "all_pairs": 3 * len(windows),
        "matched_peak_gap_percentiles": (
            dict(
                zip(("p50", "p90", "p99"), np.percentile(gaps, [50, 90, 99]).tolist(), strict=True)
            )
            if gaps
            else {}
        ),
        "causal_choice_counts": choices.tolist(),
        "uniform_peak_sum": baseline,
        "causal_peak_sum": causal,
        "oracle_peak_sum": oracle,
        "causal_peak_saving_percent": 100 * (1 - causal / baseline),
        "oracle_peak_saving_percent": 100 * (1 - oracle / baseline),
    }, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    loaded = [load(args.inputs / name, digest) for name, digest in FILES.items()]
    if len({task for task, _, _ in loaded}) != len(FILES):
        raise ValueError("expected distinct held-out tasks")
    rng = np.random.default_rng(SEED)
    one_layer = np.arange(EXPERTS)
    placements = {
        "contiguous": np.tile(one_layer // (EXPERTS // RANKS), (LAYERS, 1)),
        "round_robin": np.tile(one_layer % RANKS, (LAYERS, 1)),
        "shuffled_per_layer": np.stack([rng.permutation(EXPERTS) % RANKS for _ in range(LAYERS)]),
    }
    streams = [routes for _, _, routes in loaded]
    summary = {
        "dataset_revision": "110677e41b102126aa98f820cbf7b2190c35a3d6",
        "inputs": FILES,
        "widths": WIDTHS,
        "seed": SEED,
        "source_rows": [len(s) for s in streams],
        "position_origins": [origin for _, origin, _ in loaded],
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "placements": {},
    }
    data = {}
    for name, ranks in placements.items():
        summary["placements"][name], data[name] = examine(streams, ranks)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, payload in (("summary", summary), ("windows", data)):
        with (args.output / f"{name}.json").open("x") as out:
            json.dump(payload, out, indent=2 if name == "summary" else None, allow_nan=False)
            out.write("\n")


if __name__ == "__main__":
    main()
