"""Describe T=1 first-token agreement by public prompt in 64-offer groups."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ARMS = ("plain", "plain-repeat", "snapshot", "compact")


def compare(runs):
    counts = {arm: [Counter() for _ in range(8)] for arm in ARMS}
    prompt_digests = set()
    for run in runs:
        for group in range(3):
            for arm in ARMS:
                cell = run / arm / f"t1-n64-r{group}"
                config = json.loads((cell / "metadata.json").read_text())
                prompt_digests.add(config["prompt_sha256"])
                if (config["offered"], config["temperature"], config["group"]) != (64, 1, group):
                    raise ValueError(f"unexpected workload in {cell}")
                rows = [
                    json.loads(line) for line in (cell / "requests.jsonl").read_text().splitlines()
                ]
                if [r["i"] for r in rows] != list(range(64)):
                    raise ValueError(f"incomplete cell {cell}")
                for r in rows:
                    prompt_index = (r["i"] + group) % 8
                    counts[arm][prompt_index][r["output_ids"][0]] += 1
    if len(prompt_digests) != 1:
        raise ValueError("prompt sets differ")
    pairs = [("plain", a) for a in ARMS[1:]] + [("snapshot", "compact")]
    distances = {}
    for a, b in pairs:
        tv = []
        for x, y in zip(counts[a], counts[b], strict=True):
            n, m = x.total(), y.total()
            tv.append(0.5 * sum(abs(x[t] / n - y[t] / m) for t in x.keys() | y.keys()))
        distances[f"{a}_vs_{b}"] = {"per_prompt": tv, "macro_mean": mean(tv)}
    return {"runs": [r.name for r in runs], "counts": counts, "empirical_tv": distances}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    if len({r.resolve() for r in args.runs}) != len(args.runs):
        p.error("each independent run may only be counted once")
    print(json.dumps(compare(args.runs), indent=2))
