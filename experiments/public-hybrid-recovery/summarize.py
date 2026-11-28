"""Check raw groups and summarize end-to-end timings and greedy token agreement."""

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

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
    details = [r["meta_info"] for r in rows]
    for i, (record, tokens) in enumerate(zip(details, ids, strict=True)):
        expected = meta["prompt_token_counts"][(i + meta["group"]) % 8]
        if record["prompt_tokens"] != expected or record["completion_tokens"] != len(tokens):
            raise ValueError(f"server token accounting differs in {cell}, request {i}")
    verify = sum(m.get("spec_verify_ct", 0) for m in details)
    counters = {
        "queue_median_ms": 1000 * median(m["queue_time"] for m in details),
        "queue_max_ms": 1000 * max(m["queue_time"] for m in details),
        "retractions": sum(m["num_retractions"] for m in details),
        "accepted_drafts": sum(m.get("spec_accepted_drafts", 0) for m in details),
        "verify_windows": verify,
        "observed_output_tokens_per_verify": sum(map(len, ids)) / verify if verify else None,
        "group_output_tokens_per_second": sum(map(len, ids)) / summary["group_seconds"],
    }
    return meta, summary["group_seconds"], ids, counters


def deployment(run):
    engines = {}
    for arm in ARMS:
        config = json.loads((run / arm / "server-info.json").read_text())["internal_states"][0]
        if config["enable_linear_replayssm_spec"] != (arm == "compact"):
            raise ValueError(f"unexpected replay configuration in {arm}")
        if bool(config["speculative_algorithm"]) != (arm in {"snapshot", "compact"}):
            raise ValueError(f"unexpected draft configuration in {arm}")
        log = (run / arm / "server.log").read_text()
        engines[arm] = {
            "running_limit": config["effective_max_running_requests_per_dp"],
            "memory_usage": config["memory_usage"],
            "peak_logged_running_requests": max(map(int, re.findall(r"#running-req: (\d+)", log))),
        }
    return engines


def sampled_residency(run):
    """Device-wide high-water samples during any sampled 64-offer group on this node."""
    if not (run / "memory.csv").exists():
        return None
    intervals = []
    for cell in run.glob("*/t1-n64-*/summary.json"):
        summary = json.loads(cell.read_text())
        begin = summary["dispatch_unix_s"]
        intervals.append((begin, begin + summary["group_seconds"]))
    peaks = {}
    with (run / "memory.csv").open() as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            local = datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
            unix = local.replace(tzinfo=ZoneInfo("Europe/Zurich")).timestamp()
            if any(start <= unix <= end for start, end in intervals):
                gpu = row["uuid"]
                peaks[gpu] = max(peaks.get(gpu, 0), int(row["memory.used [MiB]"]))
    if len(peaks) != 4:
        raise ValueError("missing device samples in the 64-offer intervals")
    return peaks


def summarize(run):
    results = {"deployment": deployment(run), "sampled_n64_peak_mib": sampled_residency(run)}
    for temperature, size in [(0, 1), (0, 8), (1, 8), (1, 64)]:
        seconds = {a: [] for a in ARMS}
        group_counters = {a: [] for a in ARMS}
        agreements = {a: [] for a in (*ARMS[1:], "compact_vs_snapshot")}
        for repeat in range(3):
            outputs = {}
            reference = None
            for arm in ARMS:
                cell = run / arm / f"t{temperature}-n{size}-r{repeat}"
                config, elapsed, outputs[arm], counters = read_group(cell, size)
                group_counters[arm].append(counters)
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
            "engine_and_client_counters": group_counters,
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
