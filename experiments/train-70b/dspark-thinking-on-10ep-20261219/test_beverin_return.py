"""Exercise the cross-cluster handoff without requiring Slurm or model data."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "methods/dspark/train/thinking-on"),
    str(ROOT / "methods/dspark/beverin"),
]

import beverin_return as handoff  # noqa: E402
from test_ten_resume import file_hash, save  # noqa: E402


@pytest.fixture
def released(tmp_path, monkeypatch):
    run = tmp_path / handoff.RECOVERY / "training/runs/opb70b-on-10ep-dec22"
    archived = tmp_path / "published"
    monkeypatch.setattr(handoff, "RESULTS", archived)
    claim = tmp_path / "clariden-claim-4346115"
    request = tmp_path / handoff.CLAIM
    receipt = tmp_path / "provenance/4346887-cancelled/accounting.psv"
    copy = archived / "4346887/cancelled/accounting.psv"
    for path in (run, claim, request, receipt.parent, copy.parent):
        path.mkdir(parents=True)
    for folder in (request, copy.parent.parent):
        save(folder, "sbatch-result.json", {"stdout": "4346887\n"})
    (claim / "submission.txt").write_text(str(request) + "\n")
    record = (
        "JobID|JobName|State|AllocNodes|ElapsedRaw|Submit|Start|End|Partition|Account\n"
        "4346887|opb70b-on-10ep-cuda|CANCELLED by 1186|0|0|2026-12-30T06:12:23|Unknown|"
        "2026-12-30T12:00:00|preemptable|infra01\n"
    )
    receipt.write_text(record)
    copy.write_text(record)
    return run, request, receipt, copy


def test_reject_an_unreleased_or_started_writer(tmp_path, released):
    run, request, receipt, copy = released
    handoff.check_release(tmp_path, run)
    record = receipt.read_text()
    for bad in ("PENDING|0|0", "CANCELLED|16|0", "CANCELLED|0|6", "PREEMPTED|16|500"):
        for path in (receipt, copy):
            path.write_text(record.replace("CANCELLED by 1186|0|0", bad))
        with pytest.raises(ValueError):
            handoff.check_release(tmp_path, run)
    receipt.write_text(record)
    with pytest.raises(ValueError):
        handoff.check_release(tmp_path, run)
    copy.write_text(record)
    for path in (
        request / "started.txt",
        request / "4346887.out",
        tmp_path / "clariden-claim-4346115/job-id.txt",
        run / "deployments/4346887",
    ):
        path.parent.mkdir(exist_ok=True)
        path.touch()
        with pytest.raises(ValueError):
            handoff.check_release(tmp_path, run)
        path.unlink()
    (request / "sbatch-result.json").write_text("{}")
    with pytest.raises(ValueError):
        handoff.check_release(tmp_path, run)


def test_full_return_preserves_input_once(tmp_path, monkeypatch, released):
    run = released[0]
    live = run / "checkpoints/0"
    proof = tmp_path / "provenance/4346809-recovery"
    archive = handoff.RESULTS / "4346809/finish"
    submit = tmp_path / "after-4346115"
    data = submit / "data-provenance"
    for path in (live, proof, archive, data):
        path.mkdir(parents=True)
    monkeypatch.setenv("DATA_PROVENANCE", str(data))
    records = [{"epoch": 1}]
    hashes = {name: save(live, name, {"name": name}) for name in handoff.resume.CHECKPOINT_FILES}
    for path in (live, proof):
        save(path, "verified-finite.json", {"finite": True})
    digest = save(proof, "finiteness-scan.json", dict(sha256=hashes))
    save(proof, "validated-epochs.json", records)
    manifest = "".join(f"{file_hash(p)}  {p.name}\n" for p in sorted(proof.iterdir()))
    for path in (proof, archive):
        (path / "manifest.sha256").write_text(manifest)

    def recovered(folder, evidence, step, stop, scan_hash, *, full):
        assert (folder, evidence, step, stop, scan_hash) == (run, proof, 21993, 25400, digest)
        return {"all_files_hashed": full}

    # test_clariden_resume covers the failed audit, receipt totals and 224 logs.
    monkeypatch.setattr(handoff.resume, "recovered", recovered)

    def check(full, step=21993):
        return handoff.verify_return(run, "4346115", step, 25400, digest, full=full)

    assert not check(False)["all_files_hashed"]
    assert not (submit / "resume-checkpoint").exists()
    with pytest.raises(ValueError, match="range"):
        check(False, 21460)
    (proof / "manifest.sha256").write_text("invalid")
    with pytest.raises(ValueError, match="manifest"):
        check(False)
    (proof / "manifest.sha256").write_text(manifest)
    monkeypatch.setattr(handoff.resume, "validations", lambda *args: [])
    with pytest.raises(ValueError, match="history"):
        check(True)
    monkeypatch.setattr(handoff.resume, "validations", lambda *args: records)
    assert check(True)["all_files_hashed"]
    assert handoff.resume.read(data / "resume.json") == {"all_files_hashed": True}
    assert handoff.resume.read(data / "validations.json") == records
    for name, expected in hashes.items():
        assert file_hash(submit / "resume-checkpoint" / name) == expected
    with pytest.raises(FileExistsError):
        check(True)


@pytest.mark.parametrize("repeated", [False, True])
def test_post_scan_gates_next_allocation(tmp_path, monkeypatch, repeated):
    import pilot_receipts
    from epoch_results import record_validation
    from ten_preflight import verify_resume
    from test_epoch_results import save_epoch
    from test_ten_resume import checkpoint, counts

    run = tmp_path / "runs/test"
    job = "900001"
    dep, live, digest = checkpoint(run, job, 25400)
    (dep / "data-provenance").mkdir()
    live.rename(live.parent / "last")
    first = save_epoch(live.parent, 0)
    monkeypatch.setenv("SLURM_JOB_ID", "826444")
    record_validation(first, 0)
    monkeypatch.setattr(handoff.resume, "FIRST_VALIDATION", file_hash(first / "validation.json"))
    before = handoff.resume.validations(run, 21993)
    save(dep / "data-provenance", "validations.json", before)
    second = save_epoch(live.parent, 1)
    marker = handoff.resume.read(second / "verified-finite.json")
    save(second, "verified-finite.json", dict(marker, job_id=job))
    monkeypatch.setenv("SLURM_JOB_ID", job)
    record_validation(second, 1)
    live.rename(live.parent / "second")
    (live.parent / "last").rename(live)
    save(dep, "initial-training-state.json", dict(global_step=21993, epoch=1, local_step=10736))
    (dep / "launch.sbatch").write_text("example")
    (dep / "repo-revision.txt").write_text("sha")
    proof = dict(
        job_id=job,
        revision="sha",
        payload_sha256="test",
        smoke={"complete": True},
        launch_sha256=file_hash(dep / "launch.sbatch"),
    )
    save(dep, "runtime-admission.json", proof)
    for k, v in {
        "DSPARK_TEN_PAYLOAD": "test",
        "DSPARK_TEN_PILOT": "0",
        "DSPARK_TEN_PREVIOUS": "4346115",
        "DSPARK_TEN_FROM": "21993",
        "BEVERIN_SEGMENT_STEPS": "25400",
    }.items():
        monkeypatch.setenv(k, v)
    totals = dict(counts(25400), replayed_rank_updates=int(repeated))
    monkeypatch.setattr(pilot_receipts, "audit_consumption", lambda *args: totals)
    if repeated:
        with pytest.raises(ValueError, match="consumption"):
            pilot_receipts.verify_segment(live, dep, tmp_path / "packs")
        assert not (dep / "validated-epochs.json").exists()
        with pytest.raises(ValueError, match="replay"):
            verify_resume(run, job, 25400, 31355, digest, full=False)
        return
    pilot_receipts.verify_segment(live, dep, tmp_path / "packs")
    assert handoff.resume.read(dep / "validated-epochs.json") == handoff.resume.validations(
        run, 25400
    )
    assert verify_resume(run, job, 25400, 31355, digest, full=True)["step"] == 25400
    (second / "model.safetensors").write_bytes(b"touched")
    with pytest.raises(ValueError, match="archive|validation"):
        verify_resume(run, job, 25400, 31355, digest, full=True)
