"""Use the actual Beverin allocation only after its exact Clariden counterpart is held."""

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from teacher_cohorts import file_hash, load, publish, verify_admission_links, weight_hashes
from teacher_lease import ACCOUNT, info, live_budget_error, locked, slots, verify_plan


def replace(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value))
    os.replace(str(temp), str(path))


def check_files(private, ready):
    attempts = {p.name for p in private.glob("attempt-*.jsonl")}
    if not attempts or attempts != set(ready["attempts"]):
        raise ValueError("AMD attempt membership changed")
    for name, seal in ready["attempts"].items():
        p = private / name
        if (
            not re.fullmatch(r"attempt-\d+-\d+\.jsonl", name)
            or p.stat().st_size != seal["bytes"]
            or file_hash(p) != seal["sha256"]
        ):
            raise ValueError("AMD attempt bytes changed")
    return attempts


def publication(data, grant, admit, private):
    part = grant["part"]
    ready = load(private / "READY.json")
    source = data / "source/prompts/parts" / f"part-{part:03d}.jsonl"
    if (
        any(ready.get(k) != v for k, v in admit["fingerprint"].items())
        or ready["limit"] is not None
        or ready["source_sha256"] != file_hash(source)
        or ready["expected_turns"] != ready["accounted_turns"]
    ):
        raise ValueError("sealed AMD output does not match its source and pilot runtime")
    names = check_files(private, ready)
    outputs = data / "teacher-handoff"
    for name in names:
        job = name.split("-")[1]
        launch = private / ("launch-" + job)
        if weight_hashes(launch) != admit["weight_files"]:
            raise ValueError("destination weight manifest differs from pilot")
        evidence = load(outputs / "grants" / (job + ".json"))
        if any(
            evidence.get(k) != grant[k]
            for k in ("part", "slot", "runtime_revision", "admission_sha256", "source_hold_sha256")
        ):
            raise ValueError("destination attempt has no matching held-source authorization")
    certificate = {
        "part": part,
        "source_hold_sha256": grant["source_hold_sha256"],
        "slot": grant["slot"],
        "batch": grant["batch"],
        "runtime_revision": grant["runtime_revision"],
        "admission_sha256": grant["admission_sha256"],
        "private_output": str(private),
        "ready_sha256": file_hash(private / "READY.json"),
        "final_job": str(ready["job"]),
    }
    return certificate, names


def publish_part(data, grant, admit, private, canonical):
    certificate, names = publication(data, grant, admit, private)
    outputs = data / "teacher-handoff"
    part = grant["part"]
    allowed = {"generate.lock", "READY.json"} | names
    if any(p.name not in allowed for p in canonical.iterdir()):
        raise ValueError("canonical directory contains another producer's output")
    for name in sorted(names):
        path = canonical / name
        if path.exists() and not path.samefile(private / name):
            raise ValueError("canonical destination conflict")
        if not path.exists():
            os.link(str(private / name), str(path))
    publish(outputs / "published" / f"part-{part:03d}.json", certificate)
    dest = canonical / "READY.json"
    if dest.exists():
        if not dest.samefile(private / "READY.json"):
            raise ValueError("canonical READY conflict")
    else:
        os.link(str(private / "READY.json"), str(dest))


def restore_publication(data, part):
    """Restore canonical links only from the exact original private, hash-verified output."""
    stem = f"part-{part:03d}"
    root = data / "teacher-handoff"
    cert = load(root / "published" / (stem + ".json"))
    revision = cert["runtime_revision"]
    private = root / "outputs" / revision / stem
    approval = root / "admissions" / (revision + ".json")
    if (
        cert["part"] != part
        or cert["private_output"] != str(private)
        or file_hash(approval) != cert["admission_sha256"]
        or file_hash(root / "holds" / (stem + ".json")) != cert["source_hold_sha256"]
    ):
        raise ValueError("published AMD cohort, admission or source hold changed")
    admitted = load(approval)
    verify_admission_links(data, admitted)
    grant = load(root / "grants" / (cert["final_job"] + ".json"))
    dest = data / "parts" / stem
    with locked(dest / "generate.lock"):
        rebuilt, names = publication(data, grant, admitted, private)
        if rebuilt != cert:
            raise ValueError("private AMD publication no longer matches the original certificate")
        expected = names | {"READY.json"}
        if any(p.name not in expected | {"generate.lock"} for p in dest.iterdir()):
            raise ValueError("unexpected canonical files require operator repair")
        conflicts = [
            p for p in dest.iterdir() if p.name in expected and not p.samefile(private / p.name)
        ]
        if conflicts:
            archive = data / "recovery" / (stem + "-beverin")
            archive.mkdir(parents=True, exist_ok=True)
            previous = Path(tempfile.mkdtemp(prefix="canonical-", dir=str(archive)))
            for old in conflicts:
                old.rename(previous / old.name)
        publish_part(data, grant, admitted, private, dest)


def work(data, plan_path, slot_number):
    plan = verify_plan(data, plan_path)
    if not 0 <= slot_number < plan["workers"]:
        raise ValueError("worker slot outside configured batch")
    slot = dict(slots(plan))[slot_number]
    root = data / "teacher-handoff"
    jid = os.environ["SLURM_JOB_ID"]
    sched = info(jid)
    if (
        sched["JobId"] != jid
        or sched["JobState"] != "RUNNING"
        or sched["Account"] != ACCOUNT
        or sched["Partition"] != "mi300"
        or sched["NumNodes"] != "1"
        or not re.fullmatch(r"opb70-beverin-[a-f0-9]{24}", sched["Comment"])
    ):
        raise ValueError("worker is not a live tagged one-node MI300 allocation")
    source = Path(
        load(root / "admissions" / (plan["runtime_revision"] + ".json"))["generation_source"]
    )
    admit = load(root / "admissions" / (plan["runtime_revision"] + ".json"))
    if source.name != plan["runtime_revision"] or any(
        file_hash(source / name) != sha for name, sha in admit["runtime_source_sha256"].items()
    ):
        raise ValueError("destination launcher differs from the pilot source")
    marker = root / "workers" / (jid + ".json")
    marker.parent.mkdir(exist_ok=True)
    grant_path = root / "grants" / (jid + ".json")
    base = {
        "slot": slot,
        "job": jid,
        "cluster": "beverin",
        "slurm_tag": sched["Comment"],
        "node": sched["NodeList"],
        "plan_sha256": file_hash(plan_path),
    }
    # No source shard is reserved by the queued job; only a real, running job advertises capacity.
    deadline = time.monotonic() + 600
    while not grant_path.exists():
        if (
            time.monotonic() >= deadline
            or (root / "STOP").exists()
            or (plan_path.parent / str(slot_number) / "fenced.json").exists()
            or (data / "control/PAUSE").exists()
        ):
            raise RuntimeError("standby ended without an assigned source shard")
        replace(marker, dict(base, heartbeat=int(time.time())))
        time.sleep(5)
    verify_plan(data, plan_path)
    grant = load(grant_path)
    if (
        grant["slot"] != slot
        or grant["job"] != jid
        or grant["part"] not in plan["eligible_parts"]
        or grant["admission_sha256"] != plan["admission_sha256"]
        or grant["plan_sha256"] != file_hash(plan_path)
    ):
        raise ValueError("unrecognized live-worker grant")
    part = grant["part"]
    if file_hash(root / "holds" / f"part-{part:03d}.json") != grant["source_hold_sha256"]:
        raise ValueError("source hold proof was replaced")
    private = root / "outputs" / plan["runtime_revision"] / f"part-{part:03d}"
    canonical = data / "parts" / f"part-{part:03d}"
    with locked(canonical / "generate.lock"):
        if (root / "returned" / f"part-{part:03d}.json").exists():
            raise ValueError("source ownership has been returned to Clariden")
        if any(
            p.name not in {"generate.lock", "READY.json"} and not (private / p.name).is_file()
            for p in canonical.iterdir()
        ):
            raise ValueError("refusing to resume another platform's partial output")
        env = dict(
            os.environ,
            DATA=str(data),
            REPO_ROOT=str(source),
            ENVIRONMENT=str(source / "methods/dspark/beverin/env-teacher-native.toml"),
            BEVERIN_IMAGE_SHA256=admit["fingerprint"]["image_sha256"],
        )
        if grant.get("live_trial") != plan.get("live_trial"):
            raise ValueError("saved grant differs from live decision")
        error = live_budget_error(data, plan, base, time.time())
        if error:
            raise ValueError(error)
        subprocess.check_call(
            [
                "srun",
                "--ntasks=1",
                "--network=disable_rdzv_get",
                "--environment=" + env["ENVIRONMENT"],
                "bash",
                str(source / "methods/dspark/beverin/teacher-node.sh"),
                f"{part:03d}",
                str(private),
            ],
            env=env,
        )
        publish_part(data, grant, admit, private, canonical)
