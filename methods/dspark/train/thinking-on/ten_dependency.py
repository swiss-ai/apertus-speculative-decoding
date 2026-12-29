"""Bind one Slurm afterok job to a scheduled segment, then read its actual stop on allocation."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

from epoch_order import SCHEDULE, pinned_schedule


def batch_exports(script, script_hash):
    if hashlib.sha256(script).hexdigest() != script_hash:
        raise ValueError("batch script differs from the pinned revision")
    return dict(
        line[7:].split("=", 1)
        for line in script.decode().splitlines()
        if line.startswith("export ") and "=" in line
    )


def budget_row(target):
    """Keep previously submitted stops valid and reject ambiguous successors."""
    matches = []
    for name in ("allocation_budget.tsv", "remaining_budget.tsv"):
        with SCHEDULE.with_name(name).open() as stream:
            matches.extend(
                row
                for row in csv.DictReader(stream, delimiter="\t")
                if int(row["prior_global_step"]) == target
            )
    (row,) = matches
    return row


def covers_validation_start(target, step):
    """Original windows have no reserve. Revised ones reserve ten minutes."""
    margin = int(budget_row(target).get("max_early_updates", 0))
    return 0 <= target - step <= margin


def forecast(script, script_hash, run, *, validation_hash=None, check_weights=False):
    """A window containing validation also needs the reviewed prior epoch record."""
    run = Path(run)
    exports = batch_exports(script, script_hash)
    if (
        exports["RUN_ID"] != run.name
        or exports["DSPARK_TEN_EPOCH"] != "1"
        or exports["DSPARK_TEN_PILOT"] != "0"
        or exports["EPOCHS"] != "10"
        or exports["NODES"] != "16"
    ):
        raise ValueError("unexpected predecessor recipe")
    target = int(exports["BEVERIN_SEGMENT_STEPS"])
    row = budget_row(target)
    stop = int(row["last_update"])
    plan = pinned_schedule()
    epoch = plan["updates_per_epoch"]
    hours = (int(row["budget_minutes"]) + 59) // 60
    if not (0 < target < stop < plan["total_updates"] and stop % epoch and 1 <= hours <= 24):
        raise ValueError("invalid dependency window")
    completed = target // epoch
    if validation_hash is not None:
        if (
            not completed
            or stop // epoch != completed + 1
            or row["validate_epoch"] != str(completed + 1)
            or hours != 24
        ):
            raise ValueError("expected one intermediate validation with a prior result")
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "beverin"))
        from epoch_results import checked_validation

        folder = run / "checkpoints" / "epochs" / f"epoch-{completed - 1}"
        if hashlib.sha256((folder / "validation.json").read_bytes()).hexdigest() != validation_hash:
            raise ValueError("previous validation digest changed")
        checked_validation(folder, completed - 1, plan, check_weights=check_weights)
    elif completed != stop // epoch or row["validate_epoch"]:
        raise ValueError("review validation timing after the preceding allocation completes")
    return target, stop, f"{hours:02d}:00:00"


def resolve(run, job, script_hash, stop, *, validation_hash=None):
    """The scan is produced after submission. Its hash must come from the same job's audit."""
    dep = run / "deployments" / job
    target, expected_stop, _ = forecast(
        (dep / "launch.sbatch").read_bytes(),
        script_hash,
        run,
        validation_hash=validation_hash,
        check_weights=True,
    )
    step, digest = checked_predecessor(dep, script_hash, target)
    if stop != expected_stop or (
        validation_hash is not None and not covers_validation_start(target, step)
    ):
        raise ValueError("predecessor evidence does not match the dependency")
    return step, digest


def checked_predecessor(dep, script_hash, target):
    job = dep.name
    proof = json.loads((dep / "runtime-admission.json").read_text())
    receipt = json.loads((dep / "segment-receipts.json").read_text())
    initial = json.loads((dep / "initial-training-state.json").read_text())
    step = receipt["global_step"]
    epoch = pinned_schedule()["updates_per_epoch"]
    if (
        proof["job_id"] != job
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
    folder = Path(os.environ["WORK"]) / "runs" / os.environ["RUN_ID"]
    validation = os.environ.get("DSPARK_TEN_LAST_VALIDATION")
    if sys.argv[1:] == ["forecast"]:
        _, end, wall = forecast(sys.stdin.buffer.read(), pin, folder, validation_hash=validation)
        print(end, wall)
    elif sys.argv[1:] == ["resolve"]:
        previous = os.environ["DSPARK_TEN_PREVIOUS"]
        stop = int(os.environ["BEVERIN_SEGMENT_STEPS"])
        print(*resolve(folder, previous, pin, stop, validation_hash=validation))
    else:
        raise SystemExit("expected forecast or resolve")
