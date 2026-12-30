"""Check that only a clean, audited CUDA segment can seed another allocation."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "methods/dspark/train/thinking-on"),
    str(ROOT / "methods/dspark/beverin"),
]

import clariden_resume as resume  # noqa: E402
from epoch_results import record_validation  # noqa: E402
from test_epoch_results import save_epoch  # noqa: E402
from test_ten_resume import file_hash, save  # noqa: E402


def test_qualification(tmp_path, monkeypatch):
    job = resume.TRIAL
    run = tmp_path / "runs/opb70b-on-10ep-dec22"
    dep = run / "deployments" / job
    dep.mkdir(parents=True)
    proof = tmp_path / "proof"
    proof.mkdir()
    monkeypatch.setenv("SLURM_JOB_ID", "826444")
    folder = save_epoch(run / "checkpoints", 0)
    record_validation(folder, 0)
    pin = file_hash(folder / "validation.json")
    audit = save(dep, "job-audit.json", {"status": "ok"})
    save(proof, "job-audit-summary.json", dict(audit_sha256=audit))
    scan = save(proof, "finiteness-scan.json", {"finite": True})
    row = (
        "JobID|State|ExitCode|AllocNodes|AllocTRES\n"
        + f"{job}|COMPLETED|0:0|16|billing=16,gres/gpu=64\n"
    )
    accounting = proof / "accounting.psv"
    accounting.write_text(row)
    data = dict(
        job=job,
        global_step=21524,
        cumulative_rank_updates=21524 * 32,
        training_and_extraction_verified=True,
        all_resume_files_rehashed=True,
        original_unchanged=True,
        replayed_rank_updates=0,
    )
    save(proof, "progress.json", data)

    def check(previous=job, start=21524, stop=23500, digest=scan):
        return resume.verify(run, proof, previous, start, stop, digest)

    with pytest.raises(ValueError, match="first validation"):
        check()
    monkeypatch.setattr(resume, "FIRST_VALIDATION", pin)
    assert check() == [
        {
            "epoch": 1,
            "validation_sha256": pin,
            "model_sha256": file_hash(folder / "model.safetensors"),
        }
    ]
    for invalid in [
        dict(previous="4344823"),
        dict(start=21460),
        dict(stop=21524),
        dict(stop=22514),
        dict(stop=33772),
        dict(digest="0" * 64),
    ]:
        with pytest.raises(ValueError):
            check(**invalid)
    for bad in [
        dict(training_and_extraction_verified=False),
        dict(all_resume_files_rehashed=False),
        dict(original_unchanged=False),
        dict(replayed_rank_updates=32),
        dict(cumulative_rank_updates=123),
    ]:
        save(proof, "progress.json", dict(data, **bad))
        with pytest.raises(ValueError):
            check()
    save(proof, "progress.json", data)
    for bad in [
        row.replace("COMPLETED", "PREEMPTED"),
        row.replace("0:0", "1:0"),
        row.replace("gpu=64", "gpu=640"),
    ]:
        accounting.write_text(bad)
        with pytest.raises(ValueError):
            check()
    accounting.write_text(row)
    save(dep, "job-audit.json", {"status": "bad"})
    with pytest.raises(ValueError):
        check()
    save(dep, "job-audit.json", {"status": "ok"})
    assert check()
    (folder / "model.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError):
        check()


def test_snapshot(tmp_path):
    run = tmp_path / "run"
    live = run / "checkpoints/0"
    live.mkdir(parents=True)
    archive = tmp_path / "evidence"
    archive.mkdir()
    sha = {name: save(live, name, {"id": name}) for name in resume.CHECKPOINT_FILES}
    save(archive, "finiteness-scan.json", dict(sha256=sha))
    for root in (live, archive):
        save(root, "verified-finite.json", dict(finite=True))
    dest = tmp_path / "resume-checkpoint"
    resume.save_resume(run, archive, dest)
    for name, digest in sha.items():
        assert file_hash(dest / name) == digest and not (dest / name).samefile(live / name)
    with pytest.raises(FileExistsError):
        resume.save_resume(run, archive, dest)
    save(live, "optimizer_state_dict.pt", {})
    with pytest.raises(ValueError, match="preserve"):
        resume.save_resume(run, archive, tmp_path / "corrupted")
    assert file_hash(dest / "optimizer_state_dict.pt") == sha["optimizer_state_dict.pt"]


@pytest.mark.parametrize("mismatch", [None, "validation", "checkpoint"])
def test_validation_history(tmp_path, monkeypatch, mismatch):
    run = tmp_path / "run"
    dep = run / "deployments/4444444"
    dep.mkdir(parents=True)
    first = save_epoch(run / "checkpoints", 0)
    monkeypatch.setenv("SLURM_JOB_ID", "826444")
    record_validation(first, 0)
    monkeypatch.setattr(resume, "FIRST_VALIDATION", file_hash(first / "validation.json"))
    earlier = resume.validations(run, 21524)
    save(dep, "validations.json", earlier)
    second = save_epoch(run / "checkpoints", 1)
    marker = resume.read(second / "verified-finite.json")
    marker["job_id"] = "826444" if mismatch == "checkpoint" else dep.name
    save(second, "verified-finite.json", marker)
    monkeypatch.setenv("SLURM_JOB_ID", "826444" if mismatch == "validation" else dep.name)
    record_validation(second, 1)
    records = dict(job_id=dep.name, initial_step=21524, global_step=23500, replayed_rank_updates=0)
    save(dep, "segment-receipts.json", records)
    if mismatch:
        with pytest.raises(ValueError, match="new epoch belongs to another job"):
            resume.finish(run, dep, 21524)
        return
    results = resume.finish(run, dep, 21524)
    assert len(results) == 2 and results[:1] == earlier
    assert results[1]["validation_sha256"] == file_hash(second / "validation.json")
    save(dep, "segment-receipts.json", dict(records, replayed_rank_updates=1))
    with pytest.raises(ValueError):
        resume.finish(run, dep, 21524)
    save(dep, "segment-receipts.json", records)
    save(dep, "validations.json", [dict(earlier[0], model_sha256="d" * 64)])
    with pytest.raises(ValueError):
        resume.finish(run, dep, 21524)
