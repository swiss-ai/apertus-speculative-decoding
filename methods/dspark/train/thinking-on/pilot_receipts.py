"""Audit all completed updates through the latest compute-node checkpoint scan."""

import json
import os
import sys

from epoch_order import SCHEDULE
from epoch_results import CHECKPOINT_FILES, check_state, pinned_schedule, read
from export_training import audit_consumption
from pilot_gate import file_hash


def verify_pending_scan(ckpt, deployment, packfile):
    """Require the pre-validation scan and all training receipts before starting the servers."""
    plan = pinned_schedule()
    before = read(deployment / "before-validation.json")
    scan = read(deployment / "before-validation-scan.json")
    marker = check_state(ckpt, plan["total_updates"], plan)
    if (
        marker["job_id"] != os.environ["DSPARK_TEN_PREVIOUS"]
        or file_hash(ckpt / "verified-finite.json") != os.environ["DSPARK_TEN_FINAL_MARKER"]
        or scan["scan_job_id"] != deployment.name
        or scan["checkpoint"] != str(ckpt)
        or scan["finite"] is not True
        or scan["verified_finite_marker"] != marker
        or set(scan["sha256"]) != set(CHECKPOINT_FILES)
        or marker["sha256"] != scan["sha256"]
        or set(before) != {"checkpoint", "finite", "sha256", "verified_finite_marker"}
        or any(scan.get(k) != v for k, v in before.items())
    ):
        raise ValueError("unverified final validation input")
    counts = audit_consumption(deployment.parent, packfile, plan["total_updates"], plan)
    if (
        counts["verified_rank_updates"] != plan["total_rank_updates"]
        or counts["on_examples"] != plan["total_example_presentations"]
        or counts["on_tokens"] != plan["total_supervised_token_presentations"]
        or counts["off_examples"]
        or counts["off_tokens"]
        or counts["off_sampled_anchors"]
    ):
        raise ValueError("incomplete training before validation")
    with (deployment / "before-validation-receipts.json").open("x") as f:
        print(json.dumps(counts, indent=2), file=f)


def verify_segment(ckpt, deployment, packfile):
    plan = pinned_schedule()
    pilot = os.environ.get("DSPARK_TEN_PILOT") == "1"
    start = 0 if pilot else int(os.environ["DSPARK_TEN_FROM"])
    stop = 640 if pilot else int(os.environ["BEVERIN_SEGMENT_STEPS"]) or plan["total_updates"]
    initial = read(deployment / "initial-training-state.json")
    scan = read(deployment / "finiteness-scan.json")
    proof = read(deployment / "runtime-admission.json")
    if (
        initial["global_step"] != start
        or (pilot and initial != {"global_step": 0})
        or scan["scan_job_id"] != deployment.name
        or proof["job_id"] != deployment.name
        or proof["payload_sha256"] != os.environ["DSPARK_TEN_PAYLOAD"]
        or proof["revision"] != (deployment / "repo-revision.txt").read_text().strip()
        or proof["smoke"]["complete"] is not True
        or proof["launch_sha256"] != file_hash(deployment / "launch.sbatch")
        or scan["checkpoint"] != str(ckpt)
        or scan["finite"] is not True
    ):
        raise ValueError("wrong allocation, admission or initial state")
    step = read(ckpt / "training_state.json")["global_step"]
    marker = check_state(ckpt, step, plan)
    if (
        marker["job_id"] != deployment.name
        or scan["verified_finite_marker"] != marker
        or set(scan["sha256"]) != set(CHECKPOINT_FILES)
        or not start < step <= stop
        or (step == plan["total_updates"] and marker["sha256"] != scan["sha256"])
    ):
        raise ValueError("unverified segment stop")
    counts = audit_consumption(deployment.parent, packfile, step, plan)
    if (
        counts["off_examples"]
        or counts["off_tokens"]
        or counts["off_sampled_anchors"]
        or counts["verified_rank_updates"] != step * plan["ranks"]
    ):
        raise ValueError("unexpected training example or rank counts")
    record = {
        "job_id": deployment.name,
        "global_step": step,
        "initial_step": start,
        "requested_stop_reached": step == stop,
        "total_updates": plan["total_updates"],
        "next_learning_rates": marker["learning_rates"],
        "scan_sha256": file_hash(deployment / "finiteness-scan.json"),
        **counts,
    }
    name = "pilot-receipts.json" if pilot else "segment-receipts.json"
    with (deployment / name).open("x") as f:
        print(json.dumps(record, indent=2), file=f)
    if os.environ.get("DSPARK_TEN_PREVIOUS") == "4346115":
        sys.path.insert(0, str(SCHEDULE.parent))
        from beverin_return import finish

        finish(deployment)
    print("DSPARK_TEN_PILOT" if pilot else "DSPARK_TEN_SEGMENT", json.dumps(record))
