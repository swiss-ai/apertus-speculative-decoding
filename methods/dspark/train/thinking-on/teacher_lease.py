"""Transfer one materialized, held Clariden array task to a live, unassigned Beverin worker."""

import argparse
import contextlib
import fcntl
import os
import re
import subprocess
import time
from pathlib import Path

from pilot_gate import file_hash
from teacher_cohorts import load, publish, verify_admission_links

ARRAY = "4108136"
TAG = "opb70-clariden-3eb37cca3a6ed40b3153663f"
ACCOUNT = "infra01"
TERMINAL = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}


def command(argv):
    return subprocess.check_output(argv, stderr=subprocess.STDOUT, universal_newlines=True)  # noqa: UP021


def info(ident, run=command):
    text = run(["scontrol", "show", "job", "-o", ident]).strip()
    if not text or "\n" in text:
        raise ValueError("ambiguous Slurm job lookup: " + ident)
    return dict(x.split("=", 1) for x in text.split() if "=" in x)


def live_worker(data, worker, now):
    if (
        worker.get("cluster") != "beverin"
        or not re.fullmatch(r"\d+", worker["job"])
        or not (0 <= now - worker["heartbeat"] < 90)
    ):
        return False
    past = load(data / "control/beverin.json").get("history", {}).get(worker["slot"], [])
    return any(r.get("id") == worker["job"] and r.get("tag") == worker["slurm_tag"] for r in past)


def verify_single(record, part, name):
    return (
        record.get("ArrayJobId") == ARRAY
        and record.get("ArrayTaskId") == str(part)
        and re.fullmatch(r"\d+", record.get("JobId", ""))
        and record["JobId"] != ARRAY
        and record["Account"] == ACCOUNT
        and record.get("JobName") == name
        and record.get("Comment") == TAG
    )


def untouched(data, part):
    dest = data / "parts" / f"part-{part:03d}"
    return not dest.exists() or all(p.name == "generate.lock" for p in dest.iterdir())


def pending_indices(run=command):
    text = run(["squeue", "--array", "-h", "-j", ARRAY, "-o", "%F|%K|%T|%k|%j"])
    return {
        int(ix)
        for line in text.splitlines()
        if len(line.split("|")) == 5
        for parent, ix, state, tag, name in [line.strip().split("|")]
        if parent == ARRAY
        and ix.isdigit()
        and state == "PENDING"
        and tag == TAG
        and name == "opb70b-on-parts"
    }


def ticket_name(claim):
    return "opb70-handoff-" + claim["batch"] + "-" + str(claim["slot_number"])


def hold_record(claim, record):
    part, name = claim["part"], ticket_name(claim)
    if not (
        verify_single(record, part, name)
        and record.get("JobState") == "PENDING"
        and record.get("Reason") == "JobHeldUser"
        and record.get("Priority") == "0"
    ):
        return None
    return {
        "part": part,
        "array_job": ARRAY,
        "array_task": f"{ARRAY}_{part}",
        "numeric_id": record["JobId"],
        "state": record["JobState"],
        "reason": record["Reason"],
        "name": name,
        "source_tag": TAG,
    }


def recover_hold(claim, run=command):
    # Read-only recovery of an existing ticket, including a crash just after scontrol hold.
    elem = f"{ARRAY}_{claim['part']}"
    try:
        return hold_record(claim, info(elem, run))
    except subprocess.CalledProcessError:
        rows = run(["sacct", "-nPX", "-j", elem, "-o", "JobID,State%32,Comment%80"])
        for line in rows.splitlines():
            job, state, tag = line.strip().split("|")
            if job == elem and state.split()[0] in TERMINAL and tag == TAG:
                return None
        raise


def hold_one(data, claim, run=command):
    part = claim["part"]
    elem = f"{ARRAY}_{part}"
    name = ticket_name(claim)
    record = info(elem, run)
    ticket = verify_single(record, part, name)
    if record.get("JobState") != "PENDING" or not untouched(data, part):
        return None
    if ticket:
        prior = hold_record(claim, record)
        if prior:
            return prior
    if record.get("Reason") in {"JobHeldUser", "JobHeldAdmin"} or record.get("Priority") == "0":
        return None
    if not ticket:
        if part not in pending_indices(run):
            return None
        # An exact-element name change materializes a unique job. Never scancel the unsplit array.
        run(["scontrol", "update", "JobId=" + elem, "Name=" + name])
        record = info(elem, run)
    if not verify_single(record, part, name):
        raise ValueError("Slurm did not split a unique element from the incumbent array")
    if (
        record["JobState"] != "PENDING"
        or not untouched(data, part)
        or record["Reason"] in {"JobHeldUser", "JobHeldAdmin"}
        or record["Priority"] == "0"
    ):
        return None
    run(["scontrol", "hold", record["JobId"]])
    held = info(record["JobId"], run)
    receipt = hold_record(claim, held)
    if receipt and untouched(data, part):
        return receipt
    if held["JobState"] in {"RUNNING", "CONFIGURING", "COMPLETING"}:
        return None
    raise ValueError("exact incumbent element is not demonstrably user-held")


def release_one(held, run=command):
    jid = held["numeric_id"]
    if jid == ARRAY or not re.fullmatch(r"\d+", jid):
        raise ValueError("refusing to release a whole array")
    try:
        record = info(jid, run)
    except subprocess.CalledProcessError:
        accounting = run(["sacct", "-nPX", "-j", jid, "-o", "JobID,State,Comment%80"])
        if any(
            c[0] == held["array_task"] and c[1].split()[0] in TERMINAL and c[2] == TAG
            for line in accounting.splitlines()
            for c in [line.strip().rstrip("|").split("|")]
            if len(c) == 3
        ):
            return
        raise
    if not verify_single(record, held["part"], held["name"]):
        raise ValueError("source element no longer matches its immutable lease")
    if (
        record["Reason"] == "JobHeldUser"
        and record["JobState"] == "PENDING"
        and record["Priority"] == "0"
    ):
        run(["scontrol", "release", jid])


def part_claims(data):
    root = data / "teacher-handoff"
    result = {}
    for path in (root / "claims").glob("part-*.json"):
        lease = load(path)
        if not (root / "returned" / path.name).exists():
            result[lease["part"]] = lease
    return result


def plan_paths(data):
    return sorted((data / "teacher-handoff/batches").glob("*/plan.json"))


def slots(plan):
    for i in range(plan["workers"]):
        yield i, "teacher-worker:{}:{}".format(plan["batch"], i)


def decision_binding(data, batch, evidence):
    if evidence.parent != data / "teacher-handoff/decisions" / batch or not re.fullmatch(
        r"live-[0-9]+\.json", evidence.name
    ):
        raise ValueError("invalid live-economics receipt path")
    report = load(evidence)
    worker = report["destination_queue"]
    elapsed = report["rates"]["beverin"]["full_shard_seconds_including_overhead"]
    latest = (
        min(worker["start"] + worker["available_seconds"], report["projected_source_finish_unix"])
        - elapsed
    )
    if (
        report["approved"] is not True
        or worker["phase"] != "live"
        or elapsed <= 0
        or report["latest_safe_start_unix"] != latest
    ):
        raise ValueError("invalid live-economics approval or absolute deadline")
    return {
        "receipt": evidence.name,
        "sha256": file_hash(evidence),
        "job": worker["job"],
        "tag": worker["tag"],
        "latest_safe_start_unix": latest,
        "source_snapshot_unix": report["source_queue"]["unix"],
        "decision_unix": report["captured_unix"],
        "admission_sha256": report["admission_sha256"],
    }


def live_budget_error(data, plan, worker, now):
    budget = plan.get("live_trial")
    if budget is None:
        return (
            "single-worker trial lacks live evidence"
            if plan["batch"] == "overflow-777882"
            else None
        )
    try:
        record = decision_binding(
            data,
            plan["batch"],
            data / "teacher-handoff/decisions" / plan["batch"] / budget["receipt"],
        )
        if (
            record != budget
            or record["admission_sha256"] != plan["admission_sha256"]
            or (worker["job"], worker["slurm_tag"]) != (record["job"], record["tag"])
            or plan.get("attempt_limit") != 1
            or plan["workers"] != 1
            or plan["concurrency"] != 1
        ):
            return "live budget, worker, or attempt count differs from approved evidence"
        if (
            not 0 <= now - record["decision_unix"] < 120
            or not 0 <= now - record["source_snapshot_unix"] < 120
            or not now < record["latest_safe_start_unix"]
        ):
            return "live budget expired before work could start"
    except (KeyError, ValueError, OSError) as exc:
        return "invalid live budget evidence: " + str(exc)
    return None


def verify_plan(data, path):
    plan = load(path)
    root = data / "teacher-handoff"
    if (
        path.parent.name != plan["batch"]
        or not re.fullmatch(r"[a-z0-9-]{1,16}", plan["batch"])
        or plan["source_array"] != ARRAY
        or plan["source_tag"] != TAG
        or not re.fullmatch(r"[a-f0-9]{40}", plan["runtime_revision"])
        or not (
            1 <= plan["concurrency"] <= min(8, plan["workers"])
            and 1 <= plan["workers"] <= len(set(plan["eligible_parts"])) <= 256
        )
        or plan.get("attempt_limit", 3) not in (1, 2, 3)
        or any(type(i) is not int or not 0 <= i < 256 for i in plan["eligible_parts"])
    ):
        raise ValueError("invalid migration plan")
    approval = root / "admissions" / (plan["runtime_revision"] + ".json")
    if file_hash(approval) != plan["admission_sha256"]:
        raise ValueError("migration plan and native ROCm admission disagree")
    verify_admission_links(data, load(approval))
    return plan


def declare_plan(
    data, batch, approval, eligible, workers, concurrency=1, attempt_limit=3, live_decision=None
):
    if (
        not re.fullmatch(r"[a-z0-9-]{1,16}", batch)
        or approval.parent.resolve() != (data / "teacher-handoff/admissions").resolve()
    ):
        raise ValueError("invalid immutable batch name or admission path")
    if (
        len(set(eligible)) != len(eligible)
        or not (1 <= concurrency <= min(8, workers) and 1 <= workers <= len(eligible) <= 256)
        or attempt_limit not in (1, 2, 3)
        or not all(0 <= x < 256 for x in eligible)
    ):
        raise ValueError("invalid predeclared worker or cohort counts")
    record = load(approval)
    path = data / "teacher-handoff/batches" / batch / "plan.json"
    plan = {
        "batch": batch,
        "workers": workers,
        "concurrency": concurrency,
        "eligible_parts": eligible,
        "source_array": ARRAY,
        "source_tag": TAG,
        "runtime_revision": record["revision"],
        "admission_sha256": file_hash(approval),
    }
    if attempt_limit != 3:
        plan["attempt_limit"] = attempt_limit
    if live_decision is not None:
        plan["live_trial"] = decision_binding(data, batch, live_decision)
        binding = plan["live_trial"]
        error = live_budget_error(
            data, plan, {"job": binding["job"], "slurm_tag": binding["tag"]}, time.time()
        )
        if error or load(live_decision)["source_queue"]["eligible"] != eligible:
            raise ValueError(error or "trial candidates differ from the live decision")
    elif batch == "overflow-777882":
        raise ValueError("the one-worker trial requires live economic evidence")
    reserve = path.parent / "reservation.json"
    if reserve.exists():
        r = load(reserve)
        if r["runtime_revision"] != record["revision"] or r["pilot_job"] != record["job"]:
            raise ValueError("conditional standby reserved a different pilot")
    publish(path, plan)
    verify_plan(data, path)
    return path


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def reserve_standby(data, batch, pilot, revision, admission=None):
    if (
        not re.fullmatch(r"[a-z0-9-]{1,16}", batch)
        or not re.fullmatch(r"\d+", pilot)
        or not re.fullmatch(r"[a-f0-9]{40}", revision)
    ):
        raise ValueError("invalid proposal for one conditional standby")
    target = data / "teacher-handoff/batches" / batch / "reservation.json"
    record = {"batch": batch, "pilot_job": pilot, "runtime_revision": revision}
    if admission is not None:
        if (
            admission.resolve()
            != (data / "teacher-handoff/admissions" / (revision + ".json")).resolve()
        ):
            raise ValueError("standby admission path does not match the pilot revision")
        record["admission_sha256"] = file_hash(admission)
    publish(target, record)
    return target


def standby_worker(data, plan_path, slot_number):
    from teacher_worker import work

    reservation = plan_path.parent / "reservation.json"
    if not plan_path.exists():
        if slot_number != 0 or not reservation.exists():
            raise ValueError("unapproved standby")
        limit = time.monotonic() + 600
        while not plan_path.exists():
            if time.monotonic() >= limit or (data / "teacher-handoff/STOP").exists():
                publish(
                    plan_path.parent / "0/standby-expired.json",
                    {"job": os.environ["SLURM_JOB_ID"], "source_shards_assigned": 0},
                )
                return
            time.sleep(5)
    work(data, plan_path, slot_number)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action")
    conf = sub.add_parser("declare")
    for a in ("campaign", "admission"):
        conf.add_argument(a, type=Path)
    conf.add_argument("batch")
    conf.add_argument("--eligible", nargs="+", required=True, type=int)
    conf.add_argument("--workers", required=True, type=int)
    conf.add_argument("--concurrency", type=int, default=1)
    reserv = sub.add_parser("reserve")
    reserv.add_argument("campaign", type=Path)
    for arg in ("batch", "pilot", "revision"):
        reserv.add_argument(arg)
    worker = sub.add_parser("worker")
    worker.add_argument("campaign", type=Path)
    worker.add_argument("plan", type=Path)
    worker.add_argument("slot", type=int)
    a = ap.parse_args()
    if a.action == "declare":
        print(declare_plan(a.campaign, a.batch, a.admission, a.eligible, a.workers, a.concurrency))
    elif a.action == "reserve":
        print(reserve_standby(a.campaign, a.batch, a.pilot, a.revision))
    elif a.action == "worker":
        standby_worker(a.campaign, a.plan, a.slot)
