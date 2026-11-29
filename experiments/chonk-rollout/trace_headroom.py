"""Replay Chonk run timing records with a fractional reduction in client TTFT."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import namedtuple
from pathlib import Path

ARMS = {
    "plain": "nov20_drift_v0.1_v0.2/v02_high_plain",
    "stale": "nov20_drift_v0.1_v0.2/v02_high_k3",
    "quarter": "nov24_v0.2_redistill/p1_e5end_k3",
    "full": "nov24_v0.2_redistill/full_e5end_k3",
}
FRACTIONS = (0, 0.1, 0.25, 0.5, 0.75, 1)
Request = namedtuple(
    "Request", "round prompt_idx sample arrival_s ttft_s end_s close_s tokens"
)


def value(request, fraction):
    return request.end_s + request.close_s - fraction * request.ttft_s


def winner(requests, fraction):
    return max(requests, key=lambda request: value(request, fraction))


def upper_envelope(requests):
    """Build the upper envelope of end-minus-f*TTFT lines for f in [0,1]."""
    hull = []
    for request in sorted(requests, key=lambda r: (-r.ttft_s, -value(r, 0), r[:3])):
        if hull and request.ttft_s == hull[-1][1].ttft_s:
            continue
        start = -math.inf
        while hull:
            last_start, last = hull[-1]
            start = (value(last, 0) - value(request, 0)) / (
                last.ttft_s - request.ttft_s
            )
            if start > last_start:
                break
            hull.pop()
        hull.append((start if hull else -math.inf, request))
    active = []
    for index, (left, request) in enumerate(hull):
        right = hull[index + 1][0] if index + 1 < len(hull) else math.inf
        if right <= 0 or left >= 1:
            continue
        active.append(
            {
                "from_fraction": max(left, 0),
                "round": request.round,
                "prompt_idx": request.prompt_idx,
                "sample": request.sample,
            }
        )
    return active


def read_round(path, info):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 256 or info["n_ok"] != 256 or info["n_errors"] != 0:
        raise ValueError("incomplete round: " + str(path))
    ids = {(r["prompt_idx"], r["sample"]) for r in rows}
    if ids != {
        (p, i)
        for p in range(16 * info["round"], 16 * info["round"] + 16)
        for i in range(16)
    }:
        raise ValueError("unexpected 16 x 16 prompt/sample IDs: " + str(path))
    drain = info["drain_s"]["100"]
    origin = max(row["t_end"] for row in rows) - drain
    close = info["wall_s"] - drain
    if not 0 <= close < 1:
        raise ValueError("unexpected client finish overhead: " + str(path))
    requests = []
    for row in rows:
        if row["error"] or row["round"] != info["round"]:
            raise ValueError("request failed or belongs to another round")
        start, first, end = (row[k] for k in ("t_start", "t_first", "t_end"))
        if not (
            origin <= start <= first <= end and math.isclose(first - start, row["ttft"])
        ):
            raise ValueError("inconsistent client timing: " + str(path))
        requests.append(
            Request(
                row["round"],
                row["prompt_idx"],
                row["sample"],
                start - origin,
                first - start,
                end - origin,
                close,
                row["completion_tokens"],
            )
        )
    if not math.isclose(
        sum(r.tokens for r in requests), info["completion_tokens_total"]
    ):
        raise ValueError("token count mismatch")
    if not math.isclose(
        max(value(r, 0) for r in requests), info["wall_s"], abs_tol=1e-7
    ):
        raise ValueError("raw timestamps fail to reproduce the measured wall time")
    return requests, hashlib.sha256(raw).hexdigest()


def analyze(arm, requests_by_round, summaries):
    flat = [r for group in requests_by_round for r in group]
    baseline = value(winner(flat, 0), 0)
    round_baselines = [winner(group, 0) for group in requests_by_round]
    samples = []
    for f in FRACTIONS:
        final = winner(flat, f)
        latest = [winner(group, f) for group in requests_by_round]
        wall = value(final, f)
        historical_winners_only = max(
            max(value(r, f if r == round_baselines[i] else 0) for r in group)
            for i, group in enumerate(requests_by_round)
        )
        samples.append(
            {
                "arm": arm,
                "ttft_reduction": f,
                "worst_s": wall,
                "worst_saved_pct": 100 * (1 - wall / baseline),
                "median_round_s": statistics.median(value(r, f) for r in latest),
                "worst_round": final.round,
                "worst_prompt": final.prompt_idx,
                "worst_sample": final.sample,
                "rounds_changing_last": sum(
                    r != round_baselines[i] for i, r in enumerate(latest)
                ),
                "only_historical_finishers_worst_s": historical_winners_only,
            }
        )
    per_round = []
    for i, group in enumerate(requests_by_round):
        old, info = round_baselines[i], summaries[i]
        per_round.append(
            {
                "round": old.round,
                "wall_s": value(old, 0),
                "start_spread_s": max(r.arrival_s for r in group)
                - min(r.arrival_s for r in group),
                "completion_tokens": info["completion_tokens_total"],
                "historical_last_prompt": old.prompt_idx,
                "historical_last_sample": old.sample,
                "last_ttft_s": old.ttft_s,
                "last_generation_s": old.end_s - old.arrival_s - old.ttft_s,
                "preemptions": info["metrics_delta"].get("vllm:num_preemptions_total"),
                "critical_intervals": upper_envelope(group),
            }
        )
    threshold = baseline * 0.90
    required = max(
        (value(r, 0) - threshold) / r.ttft_s if r.ttft_s else math.inf
        for r in flat
        if value(r, 0) > threshold
    )
    envelope = upper_envelope(flat)
    # Cross-check each envelope segment against a direct scan, including both endpoints.
    indexed = {(r.round, r.prompt_idx, r.sample): r for r in flat}
    for pos, segment in enumerate(envelope):
        next_start = (
            envelope[pos + 1]["from_fraction"] if pos + 1 < len(envelope) else 1
        )
        line = indexed[segment["round"], segment["prompt_idx"], segment["sample"]]
        for f in [
            segment["from_fraction"],
            (segment["from_fraction"] + next_start) / 2,
            next_start,
        ]:
            if not math.isclose(
                value(line, f), value(winner(flat, f), f), abs_tol=1e-7
            ):
                raise ValueError("envelope and direct maximum disagree")
    return samples, {
        "requests": len(flat),
        "critical_intervals": envelope,
        "rounds": per_round,
        "ttft_fraction_for_10pct": required if required <= 1 else None,
    }


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handover", type=Path)
    parser.add_argument("new_output", type=Path)
    args = parser.parse_args()
    samples, reports, sources, timings = [], {}, {}, []
    for arm, name in ARMS.items():
        directory = args.handover / name
        raw = (directory / "summary.json").read_bytes()
        summary = json.loads(raw)
        if [r["round"] for r in summary["rounds"]] != list(range(8)):
            raise ValueError("expected eight complete chronological rounds")
        sources[name + "/summary.json"] = hashlib.sha256(raw).hexdigest()
        groups = []
        for info in summary["rounds"]:
            filename = "round_{}.jsonl".format(info["round"])
            group, digest = read_round(directory / filename, info)
            sources[name + "/" + filename] = digest
            groups.append(group)
            timings.extend(dict(arm=arm, **r._asdict()) for r in group)
        scenarios, report = analyze(arm, groups, summary["rounds"])
        report["logit_bias_supported"] = summary["info"]["logit_bias_supported"]
        samples.extend(scenarios)
        reports[arm] = report
    args.new_output.mkdir(parents=True)
    write_csv(args.new_output / "scenarios.csv", samples)
    write_csv(args.new_output / "request-timings.csv", timings)
    for filename, data in [
        ("critical-path.json", reports),
        ("source-sha256.json", sources),
    ]:
        (args.new_output / filename).write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n"
        )


if __name__ == "__main__":
    main()
