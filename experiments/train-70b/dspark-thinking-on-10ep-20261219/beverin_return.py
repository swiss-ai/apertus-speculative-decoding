"""Admit only the independently scanned recovery to its first Beverin allocation."""

import csv
import os
import subprocess
from pathlib import Path

import clariden_resume as resume
from clariden_recover import PREEMPTED, RESULTS, SAVED, save
from epoch_results import checked_validation, pinned_schedule
from pilot_gate import file_hash
from ten_preflight import RECOVERY

CLAIM = "clariden-after-4346115-81e96838b7ac90751e9e5d7cf7adee6da1ebe15a"
CUDA_JOB = "4346887"


def check_release(study, run):
    """A Beverin queue check cannot see a writer on Clariden."""
    claim = study / "clariden-claim-4346115"
    request = study / CLAIM
    receipt = study / "provenance/4346887-cancelled/accounting.psv"
    archived = RESULTS / CUDA_JOB
    with receipt.open() as stream:
        (row,) = csv.DictReader(stream, delimiter="|")
    if (
        file_hash(receipt) != file_hash(archived / "cancelled/accounting.psv")
        or row["JobID"] != CUDA_JOB
        or row["JobName"] != "opb70b-on-10ep-cuda"
        or row["State"].split()[0] != "CANCELLED"
        or row["AllocNodes"] != "0"
        or row["ElapsedRaw"] != "0"
        or row["Submit"] != "2026-12-30T06:12:23"
        or row["Partition"] != "preemptable"
        or row["Account"] != "infra01"
        or (claim / "submission.txt").read_text().strip() != str(request)
        or file_hash(request / "sbatch-result.json") != file_hash(archived / "sbatch-result.json")
        or any(
            os.path.lexists(str(p))
            for p in (
                claim / "job-id.txt",
                request / "started.txt",
                request / (CUDA_JOB + ".out"),
                run / "deployments" / CUDA_JOB,
            )
        )
    ):
        raise ValueError("missing proof that Clariden released the unused recovery")


def verify_return(run, previous, step, stop, scan_hash, *, full):
    study = run.parents[3]
    if (
        run != study / RECOVERY / "training/runs/opb70b-on-10ep-dec22"
        or run.resolve() != run
        or (previous, step, stop) != (PREEMPTED, SAVED, 25400)
    ):
        raise ValueError("unexpected Beverin return path or range")
    check_release(study, run)
    evidence = study / "provenance/4346809-recovery"
    expected = RESULTS / resume.SCANNER / "finish/manifest.sha256"
    if file_hash(evidence / "manifest.sha256") != file_hash(expected):
        raise ValueError("recovery manifest changed")
    subprocess.run(["sha256sum", "--quiet", "-c", "manifest.sha256"], cwd=str(evidence), check=True)
    result = resume.recovered(run, evidence, step, stop, scan_hash, full=full)
    if full:
        records = resume.validations(run, step)
        if records != resume.read(evidence / "validated-epochs.json"):
            raise ValueError("recovered epoch history changed")
        folder = study / "after-4346115"
        if Path(os.environ["DATA_PROVENANCE"]) != folder / "data-provenance":
            raise ValueError("unexpected submission directory")
        resume.save_resume(run, evidence, folder / "resume-checkpoint")
        save(folder / "data-provenance/validations.json", records)
        save(folder / "data-provenance/resume.json", result)
    return result


def finish(deployment):
    """Check both validations and the unique retained input history before a successful exit."""
    before = resume.read(deployment / "data-provenance/validations.json")
    save(deployment / "validations.json", before)
    records = resume.finish(deployment.parents[1], deployment, SAVED)
    if len(records) != 2:
        raise ValueError("missing epoch-two validation")
    save(deployment / "validated-epochs.json", records)


def verify_exit(deployment, receipts, *, full):
    """Recheck the crossing before letting a linked job use its checkpoint."""
    if receipts.get("initial_step") != SAVED or receipts.get("replayed_rank_updates") != 0:
        raise ValueError("unexpected input replay or start after recovery")
    records = resume.read(deployment / "validated-epochs.json")
    if len(records) != 2 or records[0]["validation_sha256"] != resume.FIRST_VALIDATION:
        raise ValueError("unexpected validation history after recovery")
    plan = pinned_schedule()
    for i, record in enumerate(records):
        folder = deployment.parents[1] / "checkpoints/epochs" / f"epoch-{i}"
        item = checked_validation(folder, i, plan, check_weights=full)
        if (
            record["epoch"] != i + 1
            or record["validation_sha256"] != file_hash(folder / "validation.json")
            or record["model_sha256"] != item["model_sha256"]
            or (i and item["job_id"] != deployment.name)
        ):
            raise ValueError("changed validation after recovery")
