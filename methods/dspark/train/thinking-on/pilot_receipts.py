"""Audit the first allocation after the independent compute-node checkpoint scan."""

import json
import os

from epoch_results import check_state, pinned_schedule, read
from export_training import audit_consumption
from pilot_gate import file_hash


def verify_pilot(ckpt, deployment, packfile):
    plan = pinned_schedule()
    scan = read(deployment / "finiteness-scan.json")
    proof = read(deployment / "runtime-admission.json")
    if (
        read(deployment / "initial-training-state.json") != {"global_step": 0}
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
        or set(scan["sha256"])
        != {
            "model.safetensors",
            "optimizer_state_dict.pt",
            "scheduler_state_dict.pt",
            "config.json",
            "training_state.json",
        }
        or not 0 < step <= 640
    ):
        raise ValueError("unverified pilot stop")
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
        "requested_stop_reached": step == 640,
        "total_updates": plan["total_updates"],
        "next_learning_rates": marker["learning_rates"],
        "scan_sha256": file_hash(deployment / "finiteness-scan.json"),
        **counts,
    }
    with (deployment / "pilot-receipts.json").open("x") as f:
        print(json.dumps(record, indent=2), file=f)
    print("DSPARK_TEN_PILOT", json.dumps(record))
