"""Decide whether a single Beverin shard can finish inside the remaining Clariden backlog."""

import argparse
import datetime
import math
import os
import re
import subprocess
import time
from pathlib import Path

from control import atomic
from teacher_cohorts import expected_part_runtime, file_hash, load, publish, verify_admission_links
from teacher_lease import (
    ARRAY,
    TAG,
    TERMINAL,
    declare_plan,
    info,
    locked,
    reserve_standby,
    untouched,
)

PILOT = "777882"
RUNTIME = "6bb2c5cc0c0258d63760bdb947788d25adf4bfd2"
BATCH = "overflow-777882"
PARTS = 256
CONCURRENCY = 8
WORKER_SECONDS = 12 * 3600


def run(args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)


def snapshot(data):
    """Read only. Slurm priorities and actual partial directories both affect eligibility."""
    queue = run(["squeue", "--array", "--me", "-h", "-o", "%F|%K|%T|%k|%j|%r|%Q"])
    eligible, lines = [], []
    for line in queue.splitlines():
        ident, ix, state, tag, name, reason, priority = line.split("|", 6)
        if ident != ARRAY:
            continue
        lines.append(line)
        if (
            tag == TAG
            and ix.isdigit()
            and state == "PENDING"
            and name == "opb70b-on-parts"
            and reason not in {"JobHeldUser", "JobHeldAdmin"}
            and int(priority) > 0
            and untouched(data, int(ix))
            and not (data / "teacher-handoff/claims" / f"part-{int(ix):03d}.json").exists()
        ):
            eligible.append(int(ix))
    return {
        "unix": int(time.time()),
        "slurm_rows": lines,
        "eligible": sorted(eligible, reverse=True),
        "pilot_slurm": elapsed("4107741"),
    }


def elapsed(job):
    rows = run(["sacct", "-nPX", "-j", job, "-o", "JobID,State%32,ExitCode,ElapsedRaw"])
    found = [r.split("|") for r in rows.splitlines() if r.split("|")[0] == job]
    if len(found) != 1 or found[0][1:3] != ["COMPLETED", "0:0"] or int(found[0][3]) <= 0:
        raise ValueError("missing successful pilot wall measurement for " + job)
    return {"seconds": int(found[0][3]), "slurm_row": found[0]}


def observations(data, snapshot, paired):
    output = {}
    source_pop = load(data / "source/prompts/MANIFEST.json")["total"]
    if source_pop != 1358781 or paired["coverage"]["conversations"] != 192:
        raise ValueError("unexpected source or pilot population")
    for cluster, wall in (("clariden", snapshot["pilot_slurm"]), ("beverin", elapsed(PILOT))):
        p = paired["runs"][cluster]
        if p["previously_done"] or not 0 < p["generation_seconds_this_attempt"] <= wall["seconds"]:
            raise ValueError("invalid pilot interval")
        output[cluster] = {"pilot": dict(p, conversations=192, wall=wall), "full_shards": []}
    for ready_path in sorted((data / "parts").glob("part-*/READY.json")):
        part = int(ready_path.parent.name.split("-")[1])
        r = load(ready_path)
        cluster, _ = expected_part_runtime(data, part, r)
        if r["limit"] is None and r["previously_done"] == 0:
            output[cluster]["full_shards"].append(
                {
                    "part": part,
                    "ready_sha256": file_hash(ready_path),
                    "conversations": r["conversations"],
                    "completion_tokens": r["completion_tokens"],
                    "generation_seconds_this_attempt": r["generation_seconds_this_attempt"],
                }
            )
    return source_pop, output


def assess(source_pop, observations, source, start, available_seconds, now):
    """Use the fastest observed source rate and assume eight immediately available nodes."""
    n = math.ceil(source_pop / PARTS)
    eligible = source["eligible"]
    sizes = {i: min(n, source_pop - i * n) for i in eligible}
    if len(set(eligible)) != len(eligible) or any(not 0 <= i < PARTS for i in eligible):
        raise ValueError("invalid candidate source indices")
    details = {}
    for cluster, obs in observations.items():
        points = obs["full_shards"] or [obs["pilot"]]
        seconds = [x["generation_seconds_this_attempt"] / x["conversations"] for x in points]
        if any(not math.isfinite(x) or x <= 0 for x in seconds):
            raise ValueError("invalid generation interval")
        overhead = obs["pilot"]["wall"]["seconds"] - obs["pilot"]["generation_seconds_this_attempt"]
        selected = min(seconds) if cluster == "clariden" else max(seconds)
        details[cluster] = {
            "rate_basis": "full_shards" if obs["full_shards"] else "pilot",
            "conversations_per_node_second": 1 / selected,
            "pilot_non_generation_seconds": overhead,
            "full_shard_seconds_including_overhead": n * selected + overhead,
        }
    # Exclude the trial part and all work on already-started parts.
    remaining = sum(sizes.values()) - max(sizes.values(), default=0)
    source_done = (
        source["unix"]
        + remaining / CONCURRENCY / details["clariden"]["conversations_per_node_second"]
    )
    destination_seconds = details["beverin"]["full_shard_seconds_including_overhead"]
    destination_done = start + destination_seconds
    reason = "one worker fits the allocation and the remaining eight-node backlog"
    approved = True
    if not 0 <= now - source["unix"] < 120:
        reason, approved = "source queue snapshot is stale", False
    elif not eligible:
        reason, approved = "no unopened eligible source shard", False
    elif destination_seconds >= available_seconds:
        reason, approved = "projected shard exceeds the available allocation", False
    elif destination_done >= source_done:
        reason, approved = (
            "projected worker completion reaches or exceeds the remaining source backlog",
            False,
        )
    return {
        "approved": approved,
        "reason": reason,
        "rows_total": source_pop,
        "max_rows_per_shard": n,
        "eligible_conversations": sum(sizes.values()),
        "source_backlog_conversations_excluding_trial": remaining,
        "source_parallel_nodes_assumed_immediately": CONCURRENCY,
        "rates": details,
        "worker_start_unix": start,
        "worker_available_seconds": available_seconds,
        "latest_safe_start_unix": min(start + available_seconds, source_done) - destination_seconds,
        "projected_worker_finish_unix": destination_done,
        "projected_source_finish_unix": source_done,
    }


def ended_worker(row):
    raw = run(["sacct", "-nPX", "-j", row["id"], "-o", "JobID,State%32,Comment%80,ExitCode"])
    exact = []
    for line in raw.splitlines():
        job, state, tag, code = line.split("|")
        if job == row["id"] and tag == row["tag"]:
            exact.append((state.split()[0], code))
    if len(exact) == 1 and exact[0][0] in TERMINAL:
        active = run(["squeue", "--me", "-h", "-o", "%i|%k"])
        if any(line.split("|", 1)[0] == row["id"] for line in active.splitlines()):
            return None
        return {"phase": "ended", "job": row["id"], "tag": row["tag"], "slurm": raw.strip()}
    return None


def capacity(data):
    key = "teacher-worker:" + BATCH + ":0"
    ledger = load(data / "control/beverin.json")
    submission = ledger["history"].get(key, [])
    if submission:
        if len(submission) != 1:
            raise ValueError("more than one reservation for the original single-worker decision")
        row = submission[0]
        terminal = ended_worker(row)
        if terminal:
            return terminal
        sched = info(row["id"])
        if (
            sched["JobId"] != row["id"]
            or sched["Comment"] != row["tag"]
            or sched["JobName"] != "opb70-amd-" + BATCH + "-0"
            or sched["Partition"] != "mi300"
            or sched["Account"] != "infra01"
            or sched["NumNodes"] != "1"
        ):
            raise ValueError("standby no longer matches the exact campaign allocation")
        if sched["JobState"] != "RUNNING":
            return None
        now = time.time()
        end = datetime.datetime.fromisoformat(sched["EndTime"]).timestamp()
        return {
            "phase": "live",
            "start": now,
            "available_seconds": max(0, end - now),
            "queue": sched,
            "tag": row["tag"],
            "job": row["id"],
        }
    if (
        key in ledger["intents"]
        or (data / "teacher-handoff/batches" / BATCH / "reservation.json").exists()
    ):
        return None
    argv = [
        "sbatch",
        "--test-only",
        "-A",
        "infra01",
        "-p",
        "mi300",
        "-N1",
        "-n1",
        "-c32",
        "--gpus-per-node=4",
        "--exclusive",
        "--no-requeue",
        "-t",
        "12:00:00",
        "--job-name=opb70-amd-" + BATCH + "-0",
        "--wrap=true",
    ]
    res = run(argv)
    match = re.search(r"to start at (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", res)
    if not match:
        raise ValueError(
            "no unambiguous predicted start for the actual standby resources: " + res.strip()
        )
    start = datetime.datetime.fromisoformat(match[1]).timestamp()
    return {
        "phase": "reservation",
        "start": max(time.time(), start),
        "available_seconds": WORKER_SECONDS,
        "queue": res.strip(),
        "argv": argv,
    }


def decide(data, out, admission):
    worker = capacity(data)
    if worker is None:
        return "waiting for the reserved capacity"
    if worker["phase"] == "ended":
        publish(
            out / "no-transfer.json",
            {"reason": "sole worker ended before live assignment", "worker": worker, "attempts": 1},
        )
        return "sole worker ended; no source transfer"
    source_file = out / "clariden-latest.json"
    if not source_file.exists():
        return "awaiting Clariden queue evidence"
    source = load(source_file)
    if not 0 <= time.time() - source["unix"] < 120:
        return "awaiting fresh Clariden queue evidence"
    approved = load(admission)
    if approved.get("job") != PILOT or approved.get("revision") != RUNTIME:
        raise ValueError(
            "expected the certified job and released runtime for this single-worker trial"
        )
    verify_admission_links(data, approved)
    compare = data / "teacher-handoff/pilots" / PILOT / "paired-platform.json"
    total, obs = observations(data, source, load(compare))
    now = time.time()
    decision = assess(total, obs, source, worker["start"], worker["available_seconds"], now)
    receipt = dict(
        decision,
        captured_unix=now,
        admission_sha256=file_hash(admission),
        comparison_sha256=file_hash(compare),
        trial_code_sha256=file_hash(Path(__file__)),
        measurements=obs,
        source_queue=source,
        destination_queue=worker,
    )
    # Retain each positive decision and the latest assessment.
    atomic(out / "assessment-latest.json", receipt)
    if not decision["approved"]:
        return decision["reason"]
    root = data / "teacher-handoff"
    if (root / "STOP").exists() or (data / "matched/comparison.json").exists():
        return "campaign is draining"
    if any(p.name != BATCH for p in (root / "batches").glob("*")):
        return "attention: coordinate the first trial with the additional production batch"
    action = worker["phase"]
    evidence = out / (action + "-" + str(time.time_ns()) + ".json")
    publish(evidence, receipt)
    if action == "reservation":
        reserve_standby(data, BATCH, PILOT, RUNTIME, admission)
        return "queued capacity requested; source tasks still unassigned"
    declare_plan(
        data, BATCH, admission, source["eligible"], 1, attempt_limit=1, live_decision=evidence
    )
    return "declared one worker with live-capacity and backlog evidence"


def follow(data, role, once=False):
    root = data / "teacher-handoff"
    out = root / "decisions" / BATCH
    out.mkdir(parents=True, exist_ok=True)
    admission = root / "admissions" / (RUNTIME + ".json")
    with locked(out / (role + ".lock")):
        old = ""
        while True:
            if (
                (root / "batches" / BATCH / "plan.json").exists()
                or (out / "no-transfer.json").exists()
                or (root / "STOP").exists()
                or (data / "matched/comparison.json").exists()
            ):
                return
            try:
                if not admission.exists():
                    status = "waiting for signed paired pilot admission"
                elif role == "clariden":
                    atomic(out / "clariden-latest.json", snapshot(data))
                    status = "recorded current source backlog"
                else:
                    status = decide(data, out, admission)
            except (OSError, subprocess.SubprocessError, KeyError, ValueError) as exc:
                status = "attention: " + str(exc)
            if status != old:
                print(datetime.datetime.now().isoformat(), status, flush=True)
                old = status
            if once:
                return
            time.sleep(45)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=["clariden", "beverin"])
    ap.add_argument("campaign", type=Path)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    os.umask(0o007)
    os.environ["SLURM_TIME_FORMAT"] = "%Y-%m-%dT%H:%M:%S"
    follow(args.campaign, args.role, args.once)
