"""Check raw groups and summarize end-to-end timings and greedy token agreement."""

import argparse
import json
from pathlib import Path
from statistics import median

ARMS = ("plain", "plain-repeat", "snapshot", "compact")


def read_group(cell, size):
    meta = json.loads((cell / "metadata.json").read_text())
    summary = json.loads((cell / "summary.json").read_text())
    rows = [json.loads(line) for line in (cell / "requests.jsonl").read_text().splitlines()]
    if [r["i"] for r in rows] != list(range(size)) or summary["successful"] != size:
        raise ValueError(f"incomplete group {cell}")
    ids = [r["output_ids"] for r in rows]
    if any(len(tokens) != meta["output_caps"][i % 4] for i, tokens in enumerate(ids)):
        raise ValueError(f"output length mismatch {cell}")
    if (
        max(r["finish_s"] for r in rows) != summary["group_seconds"]
        or sum(map(len, ids)) != summary["output_tokens"]
    ):
        raise ValueError(f"inconsistent group summary {cell}")
    return meta, summary["group_seconds"], ids


def summarize(run):
    results = {}
    for temperature, size in [(0, 1), (0, 8), (1, 8), (1, 64)]:
        seconds = {a: [] for a in ARMS}
        agreements = {a: [] for a in (*ARMS[1:], "compact_vs_snapshot")}
        for repeat in range(3):
            outputs = {}
            reference = None
            for arm in ARMS:
                cell = run / arm / f"t{temperature}-n{size}-r{repeat}"
                config, elapsed, outputs[arm] = read_group(cell, size)
                if (
                    config.pop("arm") != arm
                    or config["temperature"] != temperature
                    or config["offered"] != size
                    or config["group"] != repeat
                ):
                    raise ValueError(f"mislabeled cell {cell}")
                if reference is None:
                    reference = config
                if reference != config:
                    raise ValueError(f"different workloads in {cell}")
                seconds[arm].append(elapsed)
            if temperature == 0:
                for label in agreements:
                    first, second = (
                        ("snapshot", "compact") if label == "compact_vs_snapshot"
                        else ("plain", label)
                    )
                    agreements[label].append(
                        sum(a == b for a, b in zip(outputs[first], outputs[second], strict=True))
                    )
        results[f"t{temperature}-n{size}"] = {
            "group_seconds": seconds,
            "median_seconds": {a: median(s) for a, s in seconds.items()},
            "paired_compact_savings_fraction_vs_snapshot": [
                1 - c / s for c, s in zip(seconds["compact"], seconds["snapshot"], strict=True)
            ],
            "greedy_identical_requests_per_group": agreements if temperature == 0 else None,
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run), indent=2))
