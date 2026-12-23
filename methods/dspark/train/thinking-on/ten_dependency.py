"""Bind one Slurm afterok job to a scheduled segment, then read its actual stop on allocation."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

from epoch_order import SCHEDULE, pinned_schedule


def forecast(script, script_hash, run_id):
    """Use the pinned budget only for windows that cannot cross into validation."""
    if hashlib.sha256(script).hexdigest() != script_hash:
        raise ValueError("predecessor batch script differs from the pinned revision")
    exports = dict(
        line[7:].split("=", 1)
        for line in script.decode().splitlines()
        if line.startswith("export ") and "=" in line
    )
    if (
        exports["RUN_ID"] != run_id
        or exports["DSPARK_TEN_EPOCH"] != "1"
        or exports["DSPARK_TEN_PILOT"] != "0"
        or exports["EPOCHS"] != "10"
        or exports["NODES"] != "16"
    ):
        raise ValueError("unexpected predecessor recipe")
    target = int(exports["BEVERIN_SEGMENT_STEPS"])
    with SCHEDULE.with_name("allocation_budget.tsv").open() as f:
        (row,) = [
            r for r in csv.DictReader(f, delimiter="\t") if int(r["prior_global_step"]) == target
        ]
    stop = int(row["last_update"])
    epoch = pinned_schedule()["updates_per_epoch"]
    hours = (int(row["budget_minutes"]) + 59) // 60
    if (
        not 0 < target < stop
        or target // epoch != stop // epoch
        or row["validate_epoch"]
        or not 1 <= hours <= 24
    ):
        raise ValueError("review validation timing after the preceding allocation completes")
    return target, stop, f"{hours:02d}:00:00"


def resolve(run, job, script_hash, stop):
    """The scan is produced after submission. Its hash must come from the same job's audit."""
    dep = run / "deployments" / job
    target, expected_stop, _ = forecast((dep / "launch.sbatch").read_bytes(), script_hash, run.name)
    proof = json.loads((dep / "runtime-admission.json").read_text())
    receipt = json.loads((dep / "segment-receipts.json").read_text())
    initial = json.loads((dep / "initial-training-state.json").read_text())
    step = receipt["global_step"]
    epoch = pinned_schedule()["updates_per_epoch"]
    if (
        stop != expected_stop
        or proof["job_id"] != job
        or proof["launch_sha256"] != script_hash
        or receipt["job_id"] != job
        or initial["global_step"] != receipt["initial_step"]
        or not initial["global_step"] < step <= target
        or step // epoch != target // epoch
        or receipt["requested_stop_reached"] != (step == target)
    ):
        raise ValueError("predecessor evidence does not match the dependency")
    # ten_preflight.py resume --hash verifies the audit, scan, rates, ranks and checkpoint bytes.
    return step, receipt["scan_sha256"]


if __name__ == "__main__":
    pin = os.environ["DSPARK_TEN_PARENT_SCRIPT"]
    name = os.environ["RUN_ID"]
    if sys.argv[1:] == ["forecast"]:
        _, end, wall = forecast(sys.stdin.buffer.read(), pin, name)
        print(end, wall)
    elif sys.argv[1:] == ["resolve"]:
        folder = Path(os.environ["WORK"]) / "runs" / name
        previous = os.environ["DSPARK_TEN_PREVIOUS"]
        print(*resolve(folder, previous, pin, int(os.environ["BEVERIN_SEGMENT_STEPS"])))
    else:
        raise SystemExit("expected forecast or resolve")
