"""Conditional group-time oracle for paired step prices on a recorded adaptive-k schedule."""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def nonnegative(value, label):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {label}: {value}")
    return value


def score(record):
    """The step prices cover the same wall-clock interval, including commit and transitions."""
    if record["split"] != "held-out":
        raise ValueError("use held-out rollout groups for scoring")
    if record["baseline"] != "tuned-replay-adaptive-k":
        raise ValueError("the replay reference must use the frozen tuned adaptive-k policy")
    if record["correctness_passed"] is not True:
        raise ValueError("group lacks passing target correctness checks")
    if record["drafter"] not in ("matched", "stale"):
        raise ValueError("specify matched or stale drafter")
    budget = [nonnegative(b, "rank budget") for b in record["budget_bytes"]]
    if not budget or not record["steps"]:
        raise ValueError("missing rank budgets or rollout steps")
    common = nonnegative(record["outside_steps_ms"], "unprofiled wall time")
    baseline = common
    baseline_peak = [nonnegative(x, "outside peak bytes") for x in record["outside_peak_bytes"]]
    if len(baseline_peak) != len(budget):
        raise ValueError("outside peak rank count mismatch")
    if any(used > limit for used, limit in zip(baseline_peak, budget, strict=True)):
        raise ValueError("unprofiled interval exceeds the memory budget")
    # Paths that end in the same representation have the same admissible next
    # transitions. Keep the least elapsed time for each such endpoint.
    frontier = {"replay": (common, baseline_peak, 0)}
    for step in record["steps"]:
        lengths, accepted = step["draft_lengths"], step["accepted_drafts"]
        if (
            len(lengths) != len(accepted)
            or not lengths
            or any(
                type(a) is not int or type(k) is not int or not 0 <= a <= k
                for a, k in zip(accepted, lengths, strict=True)
            )
        ):
            raise ValueError("invalid accepted-prefix vector")
        next_paths = {}
        replay_reference = None
        for previous, (elapsed, peak, snapshots) in frontier.items():
            for mode, price in step["prices"].get(previous, {}).items():
                if mode not in ("snapshot", "replay"):
                    raise ValueError(f"unknown state representation {mode}")
                ms = nonnegative(price["wall_ms"], "paired elapsed ms")
                memory = [nonnegative(x, "peak bytes") for x in price["peak_bytes"]]
                if len(memory) != len(budget):
                    raise ValueError("rank count mismatch")
                if any(used > limit for used, limit in zip(memory, budget, strict=True)):
                    continue
                if previous == mode == "replay":
                    replay_reference = ms, memory
                candidate = (
                    elapsed + ms,
                    list(map(max, peak, memory)),
                    snapshots + (mode == "snapshot"),
                )
                if mode not in next_paths or candidate[0] < next_paths[mode][0]:
                    next_paths[mode] = candidate
        if replay_reference is None:
            raise ValueError("missing budget-feasible replay reference")
        ms, memory = replay_reference
        baseline += ms
        baseline_peak = list(map(max, baseline_peak, memory))
        frontier = next_paths
    oracle, peak, checkpoints = min(frontier.values(), key=lambda path: path[0])
    if baseline <= 0:
        raise ValueError("empty reference interval")
    return dict(
        group=record["group"],
        repeat=record["repeat"],
        drafter=record["drafter"],
        replay_group_ms=baseline,
        oracle_group_ms=oracle,
        savings=1 - oracle / baseline,
        replay_peak_bytes=baseline_peak,
        oracle_peak_bytes=peak,
        snapshot_steps=checkpoints,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="one held-out group and deployment repeat per JSON line"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [score(json.loads(line)) for line in args.input.read_text().splitlines() if line.strip()]
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = row["drafter"], row["group"], row["repeat"]
        if key in seen:
            raise ValueError(f"duplicate group/repeat {key}")
        seen.add(key)
        groups[key[:2]].append(row["savings"])
    if not groups:
        raise ValueError("no held-out groups")
    spread = [
        dict(
            drafter=d,
            group=g,
            repeats=len(s),
            median_savings=statistics.median(s),
            min_savings=min(s),
            max_savings=max(s),
        )
        for (d, g), s in sorted(groups.items())
    ]
    with args.output.open("x") as file:
        json.dump(dict(groups=rows, repeat_variation=spread), file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
