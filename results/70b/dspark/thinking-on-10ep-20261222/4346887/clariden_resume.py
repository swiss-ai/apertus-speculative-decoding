"""Verify the previous Clariden allocation and all completed epoch archives."""

import csv
import json
import os
import shutil
import sys
from pathlib import Path

import clariden_recover as recovery
from epoch_results import CHECKPOINT_FILES, checked_validation, pinned_schedule, read
from pilot_gate import file_hash
from ten_preflight import active_marker

SCANNER = "4346809"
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


def recovered(run, evidence, step, stop, scan_hash, *, full):
    """Admit the independently checked copy without treating preemption as success."""
    plan = pinned_schedule()
    epoch = plan["updates_per_epoch"]
    if step != recovery.SAVED or not 2 * epoch < stop < 3 * epoch:
        raise ValueError("unexpected recovery range")

    # Both callers verify every file in the recovery manifest. Bind that manifest
    # to the published result in this revision, independently of the CLI arguments.
    expected = recovery.RESULTS / SCANNER / "finish/manifest.sha256"
    if file_hash(evidence / "manifest.sha256") != file_hash(expected):
        raise ValueError("unrecognized recovery result")
    with (evidence / "accounting.psv").open() as stream:
        (row,) = csv.DictReader(stream, delimiter="|")
    with (evidence / "interrupted-accounting.psv").open() as stream:
        (interrupted,) = csv.DictReader(stream, delimiter="|")
    job = recovery.PREEMPTED
    prior = run / "deployments" / job
    root = run / "checkpoints"
    live = root / "0"
    marker = active_marker(root, job, step, plan)
    audit = read(recovery.PROOF / "job-audit-summary.json")
    result = read(evidence / "recovery.json")
    if (
        (row["JobID"], row["State"], row["ExitCode"], row["AllocNodes"])
        != (SCANNER, "COMPLETED", "0:0", "1")
        or (interrupted["JobID"], interrupted["State"], interrupted["AllocNodes"])
        != (job, "PREEMPTED", "16")
        or file_hash(prior / "job-audit.json") != audit["audit_sha256"]
        or audit["status"] != "needs_attention"
        or audit["errors"] != ["srun return code 143"]
        or audit["final_state"] != read(live / "training_state.json")
        or marker != read(recovery.PROOF / "verified-finite.json")
        or file_hash(root / "rollback-ledger.json") != file_hash(evidence / "rollback-ledger.json")
        or result != read(run / "recovery.json")
        or result["destination"] != str(run)
        or result["source"] == str(run)
        or result["job_id"] != SCANNER
        or result["preempted_job"] != job
        or result["interrupted_manifest_sha256"] != recovery.FINISH_SHA
        or result["saved_step"] != step
        or result["first_update"] != step + 1
        or result["unsaved_updates"] != recovery.OBSERVED - step
        or (root / "epochs/epoch-1").exists()
    ):
        raise ValueError("unexpected interruption or recovery history")

    scan = read(prior / "finiteness-scan.json")
    receipts = read(prior / "segment-receipts.json")
    if (
        file_hash(prior / "finiteness-scan.json") != scan_hash
        or file_hash(evidence / "finiteness-scan.json") != scan_hash
        or scan["scan_job_id"] != SCANNER
        or scan["finite"] is not True
        or scan["checkpoint"] != str(live)
        or scan["verified_finite_marker"] != marker
        or set(scan["sha256"]) != set(CHECKPOINT_FILES)
        or scan["sha256"] != {name: result["files"][name] for name in CHECKPOINT_FILES}
        or file_hash(live / "verified-finite.json") != result["files"]["verified-finite.json"]
        or receipts != read(evidence / "segment-receipts.json")
        or receipts["scan_sha256"] != scan_hash
        or receipts["scan_job_id"] != SCANNER
        or receipts["job_id"] != job
        or receipts["global_step"] != step
        or receipts["initial_step"] != recovery.START
        or receipts["requested_stop_reached"] is not False
        or receipts["next_learning_rates"] != marker["learning_rates"]
        or any(receipts[k] != v for k, v in result["retained"].items())
    ):
        raise ValueError("unexpected independent scan or retained receipts")
    recovery.verify_counts(
        receipts,
        step,
        read(recovery.PROOF / "retained-through-21993.json"),
        read(recovery.BASE / "segment-receipts.json"),
    )
    for name, digest in scan["sha256"].items():
        if (full or name not in ("optimizer_state_dict.pt", "model.safetensors")) and file_hash(
            live / name
        ) != digest:
            raise ValueError("recovery digest changed for " + name)
    if full:
        paths = sorted(run.glob("deployments/*/consumed-rank*-pid*.jsonl"))
        if (
            len(paths) != (len(recovery.JOBS) + 2) * plan["ranks"]
            or any(p.is_symlink() for p in paths)
            or {str(p.relative_to(run)): file_hash(p) for p in paths} != result["receipt_hashes"]
        ):
            raise ValueError("retained rank history changed")
    return dict(
        job_id=job,
        step=step,
        stop=stop,
        scan_sha256=scan_hash,
        learning_rates=marker["learning_rates"],
        all_files_hashed=full,
    )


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
    if mode == "after":
        records = finish(run, evidence, start)
    elif mode in ("before", "check-recovery"):
        previous = os.environ["DSPARK_TEN_PREVIOUS"]
        stop = int(os.environ["BEVERIN_SEGMENT_STEPS"])
        scan = os.environ["DSPARK_TEN_SCAN"]
        if previous == recovery.PREEMPTED:
            resume = recovered(run, evidence, start, stop, scan, full=mode == "before")
            if mode == "check-recovery":
                print("DSPARK_TEN_RESUME_OK", json.dumps(resume, sort_keys=True))
                sys.exit(0)
            records = validations(run, start)
            if records != read(evidence / "validated-epochs.json"):
                raise ValueError("recovered validation history differs from the scanned copy")
            recovery.save(Path("resume.json"), resume)
        elif mode == "before":
            records = verify(run, evidence, previous, start, stop, scan)
        else:
            raise ValueError("not the preempted allocation")
        save_resume(run, evidence, Path("resume-checkpoint"))
    else:
        raise ValueError("expected check-recovery, before or after")
    print(json.dumps(records, sort_keys=True, indent=2))
