"""Summarize fixed-length timing, worker counters, and separate CUPTI captures."""

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

LOADS = (1, 4, 16, 32)
COUNTERS = (
    "spec_decode_num_drafts_total",
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
    "num_preemptions_total",
)


def counters(path):
    sums = Counter()
    for line in path.read_text().splitlines():
        m = re.match(r"^vllm:([a-z_]+)\{[^}]+\} (\S+)$", line)
        if m and m[1] in COUNTERS:
            sums[m[1]] += float(m[2])
    return sums


def trace(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    specific = Counter()
    total = 0
    for evt in events:
        if evt.get("ph") != "X" or evt.get("cat") != "kernel":
            continue
        name = evt.get("name", "")
        duration = evt["dur"]
        total += duration
        if "kda" in name.lower() or "recoverssm" in name.lower():
            specific[name] += duration
    return dict(filename=path.name, all_kernel_sum_us=total, kda_kernel_sum_us=dict(specific))


def cell(path, profile):
    rec = json.loads((path / "summary.json").read_text())
    if not rec["passed"] or rec["profile"] != profile:
        raise ValueError(f"Incomplete {path.name}")
    before, after = counters(path / "before.prom"), counters(path / "after.prom")
    if set(after) != set(COUNTERS) or set(before) != set(COUNTERS):
        raise ValueError("Incomplete worker counters")
    delta = {k: after[k] - before[k] for k in COUNTERS}
    accepted = delta["spec_decode_num_accepted_tokens_total"]
    proposals = delta["spec_decode_num_drafts_total"]
    tokens = delta["spec_decode_num_draft_tokens_total"]
    if proposals <= 0 or tokens <= 0 or not 0 <= accepted <= tokens or min(delta.values()) < 0:
        raise ValueError("Invalid counter deltas")
    rec["node_counter_deltas"] = delta
    rec["mean_accepted_drafts_per_proposal"] = accepted / proposals
    rows = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    rec["median_server_queue_ms"] = median(row["engine_metrics"]["queue_time_ms"] for row in rows)
    if profile:
        rec["worker_traces"] = [
            trace(p) for p in sorted((path / "profiles").rglob("*.trace.json*"))
        ]
    return rec


def reduce(run):
    reports = {}
    for arm in ("snapshot", "recover"):
        fixed = run / arm / "fixed"
        meta = json.loads((fixed / "metadata.json").read_text())
        cells = {}
        for n in LOADS:
            cells[n] = {"timing": [cell(fixed / f"timing-r{r}-n{n}", False) for r in range(2)]}
            if n in (1, 32) and (fixed / f"profile-r0-n{n}/summary.json").exists():
                cells[n]["profile"] = cell(fixed / f"profile-r0-n{n}", True)
        reports[arm] = dict(metadata=meta, cells=cells)
    if reports["snapshot"]["metadata"] != reports["recover"]["metadata"]:
        raise ValueError("Inputs differ")
    pairs = {}
    for n in LOADS:
        records = [v["cells"][n]["timing"] for v in reports.values()]
        pairs[n] = [
            dict(
                repeat=r,
                snapshot_s=s["wall_s"],
                compact_s=c["wall_s"],
                compact_time_reduction=1 - c["wall_s"] / s["wall_s"],
                same_full_load_observed=s["observed_full_load_simultaneously"]
                and c["observed_full_load_simultaneously"],
            )
            for r, (s, c) in enumerate(zip(*records, strict=True))
        ]
    return dict(launch=(run / "launch.txt").read_text().splitlines(), arms=reports, matched=pairs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("x") as f:
        json.dump(reduce(args.run), f, indent=2, allow_nan=False)
        f.write("\n")
