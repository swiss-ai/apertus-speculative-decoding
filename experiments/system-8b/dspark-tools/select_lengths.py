"""Freeze the C32 screen and recompute the wall time envelope before confirmation."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import geometric_mean, mean

HEADS = ("think-on", "think-off")


def read(path):
    return json.loads(path.read_text())


def select(rates):
    return 3 if rates[3] >= 0.95 * rates[7] else 7


def freeze(lanes):
    data = {}
    durations = []
    sources = {}
    for lane in lanes:
        matrix = read(lane / "matrix.json")
        read(lane / "complete.json")
        gpu = matrix["gpu"]["uuid"]
        for cell in sorted(lane.glob("b*/c[13]*")):
            path = cell / "summary.json"
            read(cell / "complete.json")
            row = read(path)
            meta = read(cell / "metadata.json")
            if (
                row["n"] != 160
                or meta["stage"] != "screen"
                or meta["gpu"]["uuid"] != gpu
                or row["concurrency"] != meta["concurrency"]
                or not row["reliable"]
            ):
                raise ValueError(f"check pilot integrity in {cell}")
            key = (meta["block"], meta["arm"], meta["k"], meta["concurrency"])
            if key in data:
                raise ValueError(f"duplicate pilot {key}")
            data[key] = row
            sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(lane.glob("b*/elapsed.json")):
            durations.append(read(path)["seconds"])
    arms = [("plain", 0), ("plain-restart", 0), *((a, k) for a in HEADS for k in (3, 7))]
    if set(data) != {(b, a, k, c) for b in (1, 2) for a, k in arms for c in (1, 32)}:
        raise ValueError("expected both complete paired screens")
    selected = {}
    for head in HEADS:
        rates = {
            k: geometric_mean(data[b, head, k, 32]["correct_calls_s"] for b in (1, 2))
            for k in (3, 7)
        }
        selected[head] = {"k": select(rates), "rates": rates}
    measured = sum(r["seconds"] for r in data.values()) / 2
    overhead = sum(durations) / 2 - measured

    # Allow longer answers on BFCL. Multi-turn exchanges are unknown before the
    # official runs. Give a sensitivity range based on 4 to 12 requests/scenario.
    def project(n, scale):
        return overhead + measured * n / 160 * scale

    block = [project(2501 / 4, s) for s in (1, 2)]
    official = [project((3641 + 800 * turns) / 4, s) for turns, s in [(4, 1), (12, 2)]]
    projection = dict(
        screen_seconds=mean(read(lane / "complete.json")["seconds"] for lane in lanes),
        block_overhead_seconds=overhead,
        timed_seconds=measured,
        confirm_block_seconds=block,
        official_four_lanes_seconds=official,
        gpu_hours=[(32 * b + 4 * o) / 3600 for b, o in zip(block, official, strict=True)],
    )
    return dict(selected=selected, projection=projection, source_sha256=sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("lanes", nargs=2, type=Path)
    args = parser.parse_args()
    result = freeze(args.lanes)
    with args.dest.open("x") as f:
        json.dump(result, f, indent=2)
    print(result["selected"], result["projection"])
