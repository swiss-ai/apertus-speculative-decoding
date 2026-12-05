"""Coordinate a previously approved, small hardware cohort from each cluster's existing daemon."""

import time

from teacher_cohorts import file_hash, load, publish, verify_admission_links
from teacher_lease import (
    ARRAY,
    hold_one,
    live_budget_error,
    live_worker,
    locked,
    part_claims,
    pending_indices,
    plan_paths,
    recover_hold,
    release_one,
    slots,
    untouched,
    verify_plan,
)
from teacher_worker import publish_part


def draining(data):
    return (data / "teacher-handoff/STOP").exists() or (data / "matched/comparison.json").exists()


def beverin(driver):
    data = driver.data
    root = data / "teacher-handoff"
    stopped = draining(data)
    for reserve in sorted((root / "batches").glob("*/reservation.json")):
        plan_file = reserve.parent / "plan.json"
        rec = load(reserve)
        if stopped or plan_file.exists():
            continue
        slot = "teacher-worker:{}:0".format(rec["batch"])
        if driver.history.get(slot) or slot in driver.intents:
            continue
        name = "opb70-amd-" + rec["batch"] + "-0"
        dependency = rec["pilot_job"]
        if "admission_sha256" in rec:
            approval = root / "admissions" / (rec["runtime_revision"] + ".json")
            admitted = load(approval)
            if (
                file_hash(approval) != rec["admission_sha256"]
                or admitted["job"] != dependency
                or admitted["revision"] != rec["runtime_revision"]
            ):
                raise ValueError("reservation no longer matches its certified completed pilot")
            verify_admission_links(data, admitted)
            # A completed, certified pilot may have expired from Slurm's dependency database.
            dependency = ""
        return driver.submit(
            slot,
            name,
            ["bash", driver.scripts / "submit-teacher-worker.sh"],
            {
                "CAMPAIGN": str(data),
                "MIGRATION_PLAN": str(plan_file),
                "SLOT": "0",
                "WORKER_NAME": name,
                "PILOT_DEPENDENCY": dependency,
            },
        )
    for path in plan_paths(data):
        plan = verify_plan(data, path)
        last_states = {
            key: driver.finished(driver.history[key][-1]["id"])
            for _, key in slots(plan)
            if driver.history.get(key)
        }
        occupied = sum(not states for states in last_states.values())
        for slot, key in slots(plan):
            folder = path.parent / str(slot)
            if any((folder / f).exists() for f in ("complete.json", "abort.json", "fenced.json")):
                continue
            past = driver.history.get(key, [])
            if past:
                prev = past[-1]["id"]
                states = last_states[key]
                if not states:
                    continue
                grant = root / "grants" / (prev + ".json")
                if grant.is_file():
                    rec = load(grant)
                    dest = data / "parts" / f"part-{rec['part']:03d}" / "READY.json"
                    cert = root / "published" / f"part-{rec['part']:03d}.json"
                    private = (
                        root / "outputs" / plan["runtime_revision"] / f"part-{rec['part']:03d}"
                    )
                    if (private / "READY.json").is_file() and not dest.exists():
                        admission = load(root / "admissions" / (plan["runtime_revision"] + ".json"))
                        with locked(dest.parent / "generate.lock"):
                            publish_part(data, rec, admission, private, dest.parent)
                    if (
                        dest.exists()
                        and cert.exists()
                        and file_hash(dest) == load(cert)["ready_sha256"]
                    ):
                        publish(
                            folder / "complete.json",
                            {"job": prev, "part": rec["part"], "receipt_sha256": file_hash(cert)},
                        )
                        continue
                if (
                    stopped
                    or len(past) >= plan.get("attempt_limit", 3)
                    or not set(states) <= {"NODE_FAIL", "PREEMPTED", "TIMEOUT"}
                ):
                    publish(
                        folder / "abort.json",
                        {
                            "job": prev,
                            "slurm_states": states,
                            "reason": "worker terminated without a published part",
                        },
                    )
                    continue
            if stopped or occupied >= plan["concurrency"]:
                continue
            name = "opb70-amd-" + plan["batch"] + "-" + str(slot)
            return driver.submit(
                key,
                name,
                ["bash", driver.scripts / "submit-teacher-worker.sh"],
                {
                    "CAMPAIGN": str(data),
                    "MIGRATION_PLAN": str(path),
                    "SLOT": str(slot),
                    "WORKER_NAME": name,
                },
            )


def clariden(driver):
    data = driver.data
    root = data / "teacher-handoff"
    claims = part_claims(data)
    for path in plan_paths(data):
        plan = verify_plan(data, path)
        psha = file_hash(path)
        for num, slot in slots(plan):
            folder = path.parent / str(num)
            owned = next((v for v in claims.values() if v["slot"] == slot), None)
            complete = folder / "complete.json"
            abort = folder / "abort.json"
            fenced = folder / "fenced.json"
            if owned is not None and not any(p.exists() for p in (complete, abort, fenced)):
                reason = "stopped before grant" if draining(data) else None
                if not reason and "live_trial" in plan:
                    trial = plan["live_trial"]
                    reason = live_budget_error(
                        data, plan, {"job": trial["job"], "slurm_tag": trial["tag"]}, time.time()
                    )
                if reason:
                    # Only this controller grants shards. Without a grant, a fence is definitive.
                    granted = any(load(g)["slot"] == slot for g in (root / "grants").glob("*.json"))
                    if not granted:
                        publish(fenced, {"part": owned["part"], "reason": reason})
            if owned is not None and any(p.exists() for p in (complete, abort, fenced)):
                part = owned["part"]
                name = f"part-{part:03d}.json"
                held = root / "holds" / name
                if not held.exists():
                    # Reconcile a host interruption between the Slurm hold and its receipt
                    # before changing ownership back to its original producer.
                    record = recover_hold(owned)
                    if record:
                        publish(held, record)
                if complete.exists():
                    result = load(complete)
                    if (
                        result["part"] != part
                        or file_hash(root / "published" / name) != result["receipt_sha256"]
                    ):
                        raise ValueError("worker completion differs from its publication record")
                elif not fenced.exists() and not untouched(data, part):
                    raise ValueError(
                        "partial canonical publication requires recovery before releasing source"
                    )
                if held.exists():
                    release_one(load(held))
                evidence = next(p for p in (complete, abort, fenced) if p.exists())
                publish(
                    root / "returned" / name,
                    {
                        "part": part,
                        "disposition": "sealed" if complete.exists() else "untouched",
                        "worker_evidence_sha256": file_hash(evidence),
                    },
                )
                return "released incumbent element after " + evidence.stem
            if any(p.exists() for p in (complete, abort, fenced)):
                continue
            workers = []
            for marker in (root / "workers").glob("*.json"):
                w = load(marker)
                if (
                    w.get("slot") == slot
                    and w.get("plan_sha256") == psha
                    and live_worker(data, w, time.time())
                ):
                    workers.append(w)
            if len(workers) > 1:
                raise ValueError("multiple live workers for one approved slot")
            if not workers:
                continue
            w = workers[0]
            grant_path = root / "grants" / (w["job"] + ".json")
            if grant_path.exists():
                continue
            if draining(data):
                continue
            if owned is None:
                pending = pending_indices()
                candidates = [
                    i
                    for i in plan["eligible_parts"]
                    if i in pending
                    and not (root / "claims" / f"part-{i:03d}.json").exists()
                    and untouched(data, i)
                ]
                if not candidates:
                    continue
                part = candidates[0]
                owned = {
                    "part": part,
                    "batch": plan["batch"],
                    "slot": slot,
                    "slot_number": num,
                    "source_array": ARRAY,
                    "plan_sha256": psha,
                }
                publish(root / "claims" / f"part-{part:03d}.json", owned)
            part = owned["part"]
            held_path = root / "holds" / f"part-{part:03d}.json"
            error = live_budget_error(data, plan, w, time.time())
            if error:
                publish(fenced, {"part": part, "job": w["job"], "reason": error})
                return "fenced an ungranted trial: " + error
            proof = hold_one(data, owned)
            if not proof:
                publish(
                    root / "returned" / f"part-{part:03d}.json",
                    {"part": part, "disposition": "incumbent already started"},
                )
                return "kept active incumbent shard"
            publish(held_path, proof)
            if draining(data) or not live_worker(
                data, load(root / "workers" / (w["job"] + ".json")), time.time()
            ):
                return "awaiting destination worker heartbeat"
            error = live_budget_error(data, plan, w, time.time())
            if error:
                publish(fenced, {"part": part, "job": w["job"], "reason": error})
                return "fenced the held trial before grant: " + error
            publish(
                grant_path,
                {
                    **owned,
                    "job": w["job"],
                    "admission_sha256": plan["admission_sha256"],
                    "runtime_revision": plan["runtime_revision"],
                    "source_hold_sha256": file_hash(held_path),
                    **({"live_trial": plan["live_trial"]} if "live_trial" in plan else {}),
                },
            )
            return "granted source part {} to live Beverin job {}".format(part, w["job"])
