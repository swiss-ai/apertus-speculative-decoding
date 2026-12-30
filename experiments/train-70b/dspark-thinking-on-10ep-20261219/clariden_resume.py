"""Verify the previous Clariden allocation and all completed epoch archives."""

import csv
import json
import os
import shutil
import sys
from pathlib import Path

from epoch_results import CHECKPOINT_FILES, checked_validation, pinned_schedule, read
from pilot_gate import file_hash

TRIAL = "4344824"
FIRST_VALIDATION = "8592073454fe31fa62d9420c76bac2d8dc7bcfb3716ec8b75aa6f82433a9afd7"


def save_resume(run, evidence, dest):
    """Preserve the input independently before the checkpoint ring can rotate it out."""
    live = run / "checkpoints/0"
    digests = read(evidence / "finiteness-scan.json")["sha256"]
    if set(digests) != set(CHECKPOINT_FILES):
        raise ValueError("missing input checkpoint hashes")
    digests["verified-finite.json"] = file_hash(evidence / "verified-finite.json")
    dest.mkdir()
    for name, expected in digests.items():
        source, target = live / name, dest / name
        if source.is_symlink() or not source.is_file():
            raise ValueError("unexpected input checkpoint path")
        shutil.copyfile(source, target)
        if source.samefile(target) or file_hash(target) != expected:
            raise ValueError("failed to preserve " + name)


def verify(run, evidence, previous, start, stop, scan):
    plan = pinned_schedule()
    epoch = plan["updates_per_epoch"]
    total = plan["total_updates"]
    end = stop or total
    if (
        not 21524 <= start < end <= total
        or not start % epoch
        or (start == 21524) != (previous == TRIAL)
        or (end < total and not end % epoch)
        or end // epoch - start // epoch > 1
    ):
        raise ValueError("expected a mid-epoch Clariden resume with at most one validation")

    with (evidence / "accounting.psv").open() as stream:
        (row,) = csv.DictReader(stream, delimiter="|")
    progress = read(evidence / "progress.json")
    prior = run / "deployments" / previous
    summary = read(evidence / "job-audit-summary.json")
    if (
        row["JobID"] != previous
        or row["State"] != "COMPLETED"
        or row["ExitCode"] != "0:0"
        or row["AllocNodes"] != "16"
        or "gres/gpu=64" not in row["AllocTRES"].split(",")
        or progress["job"] != previous
        or progress["global_step"] != start
        or progress["cumulative_rank_updates"] != start * plan["ranks"]
        or progress["training_and_extraction_verified"] is not True
        or progress["all_resume_files_rehashed"] is not True
        or file_hash(prior / "job-audit.json") != summary["audit_sha256"]
        or file_hash(evidence / "finiteness-scan.json") != scan
        or progress["replayed_rank_updates"] != 0
        or (previous == TRIAL and progress["original_unchanged"] is not True)
    ):
        raise ValueError("expected a successful, fully verified Clariden allocation")

    receipts = validations(run, start)
    if previous != TRIAL:
        expected = read(evidence / "validated-epochs.json")
        if receipts != expected:
            raise ValueError("epoch validation differs from the previous allocation")
    return receipts


def validations(run, step):
    plan = pinned_schedule()
    epoch = plan["updates_per_epoch"]
    archives = run / "checkpoints/epochs"
    receipts = []
    for index in range(step // epoch):
        folder = archives / f"epoch-{index}"
        record = checked_validation(folder, index, plan, check_weights=True)
        digest = file_hash(folder / "validation.json")
        if not index and digest != FIRST_VALIDATION:
            raise ValueError("the first validation differs from the verified Beverin result")
        receipts.append(
            {
                "epoch": index + 1,
                "validation_sha256": digest,
                "model_sha256": record["model_sha256"],
            }
        )
    if (archives / f"epoch-{len(receipts)}").exists():
        raise ValueError("a later epoch already exists")
    return receipts


def finish(run, deployment, start):
    result = read(deployment / "segment-receipts.json")
    before = read(deployment / "validations.json")
    after = validations(run, result["global_step"])
    if (
        result["job_id"] != deployment.name
        or result["initial_step"] != start
        or result["replayed_rank_updates"] != 0
        or not start < result["global_step"] <= pinned_schedule()["total_updates"]
        or len(before) != start // pinned_schedule()["updates_per_epoch"]
        or after[: len(before)] != before
        or len(after) - len(before) > 1
    ):
        raise ValueError("unexpected consumption or validation history")
    if len(after) > len(before):
        folder = run / "checkpoints/epochs" / f"epoch-{len(before)}"
        for name in ("validation.json", "verified-finite.json"):
            if read(folder / name).get("job_id") != deployment.name:
                raise ValueError("new epoch belongs to another job in " + name)
    return after


if __name__ == "__main__":
    mode, folder, proof = sys.argv[1:]
    run, evidence = Path(folder), Path(proof)
    start = int(os.environ["DSPARK_TEN_FROM"])
    if mode == "before":
        records = verify(
            run,
            evidence,
            os.environ["DSPARK_TEN_PREVIOUS"],
            start,
            int(os.environ["BEVERIN_SEGMENT_STEPS"]),
            os.environ["DSPARK_TEN_SCAN"],
        )
        save_resume(run, evidence, Path("resume-checkpoint"))
    elif mode == "after":
        records = finish(run, evidence, start)
    else:
        raise ValueError("expected before or after")
    print(json.dumps(records, sort_keys=True, indent=2))
