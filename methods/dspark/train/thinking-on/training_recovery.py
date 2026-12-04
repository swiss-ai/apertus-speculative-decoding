"""Classify a previous 16-node job before allocating another one."""

import json
from pathlib import Path

from pilot_gate import file_hash


def inspect_run(root, previous, states, retry_count):
    checkpoint = root / "checkpoints"
    evidence = {"previous_job": previous, "slurm_states": states, "files": {}}

    def record(path):
        evidence["files"][str(path)] = file_hash(path)
        return json.loads(path.read_text())

    def decide(outcome, reason):
        return dict(evidence, outcome=outcome, reason=reason)

    numerical = checkpoint / "numerical-failure.json"
    ledger = checkpoint / "rollback-ledger.json"
    action = checkpoint / ".rollback-action.json"
    if numerical.is_file():
        record(numerical)
        return decide("hold", "numerical failure")
    if action.is_file() and record(action).get("action") == "terminal":
        return decide("hold", "terminal rollback decision")
    if ledger.is_file() and any(e.get("kind") == "terminal" for e in record(ledger)["events"]):
        return decide("hold", "terminal rollback entry")
    marker = checkpoint / "0/verified-finite.json"
    state = checkpoint / "0/training_state.json"
    scans = []
    for p in root.glob("deployments/*/finiteness-scan.json"):
        scan = record(p)
        if scan.get("finite") is not True:
            return decide("hold", "nonfinite independent checkpoint scan")
        scans.append(scan)
    if (checkpoint / "single-epoch-complete.json").is_file():
        return decide("complete", "training completion marker present")
    if not previous:
        if list(root.glob("deployments/*")) or list(checkpoint.glob("*")):
            return decide("hold", "existing run with no reconciled Slurm submission")
        return decide("submit", "first allocation")
    if not states:
        return decide("wait", "waiting for Slurm accounting")
    interruption = set(states) <= {"PREEMPTED", "TIMEOUT", "NODE_FAIL"}
    audit_path = root / "deployments" / previous / "job-audit.json"
    if states == ["COMPLETED"]:
        if not audit_path.is_file():
            return decide("hold", "completed allocation lacks a training audit")
        audit = record(audit_path)
        stopped = any(
            "DSPARK_STOP_AT reached at epoch" in p.read_text(errors="replace")
            for p in (root / "logs").glob(f"train-{previous}*-node0.log")
        )
        if not (
            str(audit["job_id"]) == previous
            and stopped
            and audit["status"] == "ok"
            and audit["return_code"] == 0
            and not audit["errors"]
            and audit["final_state"]["global_step"] > audit["initial_state"]["global_step"]
        ):
            return decide("hold", "incomplete run lacks clean planned deadline evidence")
    elif not interruption:
        return decide("hold", "unclassified or terminal Slurm exit")
    elif retry_count >= 2:
        return decide("hold", "two infrastructure interruption retries already used")
    if not marker.is_file() or not state.is_file():
        return decide("hold", "no verified resumable checkpoint")
    m, s = record(marker), record(state)
    step = s.get("global_step", 0)
    if not (m.get("finite") is True and step > 0 and m.get("global_step") == step):
        return decide("hold", "finite marker does not identify the checkpoint state")
    if states == ["COMPLETED"] and audit["final_state"] != s:
        return decide("hold", "planned-deadline audit and resume checkpoint disagree")
    required = [
        "model.safetensors",
        "optimizer_state_dict.pt",
        "scheduler_state_dict.pt",
        "config.json",
    ]
    if not all(
        (marker.parent / n).is_file() and (marker.parent / n).stat().st_size > 0 for n in required
    ):
        return decide("hold", "incomplete resume checkpoint")
    evidence["global_step"] = step
    matching = [
        scan
        for scan in scans
        if Path(scan["checkpoint"]).resolve() == marker.parent.resolve()
        and scan.get("verified_finite_marker") == m
    ]
    if not matching:
        return decide("scan", "independent finiteness scan required before resuming")
    names = ("model.safetensors", "optimizer_state_dict.pt", "config.json", "training_state.json")
    actual = {name: file_hash(marker.parent / name) for name in names}
    evidence["artifact_sha256"] = actual
    if not all(
        all(scan.get("sha256", {}).get(k) == v for k, v in actual.items()) for scan in matching
    ):
        return decide("hold", "checkpoint bytes disagree with the independent finiteness scan")
    return decide(
        "submit",
        "recoverable infrastructure interruption" if interruption else "verified planned deadline",
    )
