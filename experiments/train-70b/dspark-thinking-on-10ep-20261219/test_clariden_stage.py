"""Rehearse the copy and corruption checks on tiny substitutes for all 173 files."""

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "methods/dspark/train/thinking-on"),
    str(ROOT / "methods/dspark/beverin"),
]

import clariden_stage as stage  # noqa: E402
from epoch_results import record_validation  # noqa: E402
from test_epoch_results import save_epoch  # noqa: E402
from test_ten_resume import CHECKPOINT_FILES, checkpoint, counts, file_hash, save  # noqa: E402


def test_real_names():
    names = dict(stage.copies())
    assert len(names) == 173
    assert all(len(digest) == 64 for digest in names.values())
    assert len([name for name in names if "consumed-rank" in name]) == 160
    assert not any("mixed" in name or "qwen" in name.lower() for name in names)


def test_isolated_trial(tmp_path, monkeypatch):
    src = tmp_path / "training/runs/opb70b-on-10ep-dec22"
    dest = tmp_path / "trial/runs/opb70b-on-10ep-dec22"
    ck = src / "checkpoints"
    evidence = tmp_path / "results"
    monkeypatch.setattr(stage, "RESULTS", evidence)
    monkeypatch.setenv("SLURM_JOB_ID", "826444")
    epoch = save_epoch(ck, 0)
    record_validation(epoch, 0)
    shutil.rmtree(ck / "0")
    p = evidence / "826444/epoch-1/validation"
    p.mkdir(parents=True)
    shutil.copyfile(epoch / "validation.json", p / "validation.json")
    dep, live, _ = checkpoint(src, "826445", stage.STEP)
    state = {"global_step": stage.STEP, "epoch": 1, "local_step": 10203}
    save(live, "training_state.json", state)
    marker = stage.read(live / "verified-finite.json")
    marker.update(state)
    marker["files"]["training_state.json"] = (live / "training_state.json").stat().st_size
    save(live, "verified-finite.json", marker)
    save(ck, "rollback-ledger.json", {"events": []})
    audit = stage.read(dep / "job-audit.json")
    save(dep, "job-audit.json", dict(audit, final_state=state))
    scan = stage.read(dep / "finiteness-scan.json")
    scan.update(
        verified_finite_marker=marker,
        sha256={name: file_hash(live / name) for name in CHECKPOINT_FILES},
    )
    digest = save(dep, "finiteness-scan.json", scan)
    record = dict(counts(stage.STEP), job_id="826445", global_step=stage.STEP, scan_sha256=digest)
    save(dep, "segment-receipts.json", record)
    for job in stage.JOBS:
        archive = evidence / job / "finish"
        archive.mkdir(parents=True)
        folder = src / "deployments" / job
        folder.mkdir(exist_ok=True)
        with (archive / "runtime.sha256").open("x") as stream:
            for rank in range(32):
                path = folder / f"consumed-rank{rank:03d}-pid123.jsonl"
                path.write_text(json.dumps([job, rank]) + "\n")
                print(file_hash(path), path.relative_to(src), sep="  ", file=stream)
    for path in (
        ck / "rollback-ledger.json",
        live / "verified-finite.json",
        dep / "finiteness-scan.json",
    ):
        shutil.copyfile(path, archive / path.name)
    before = {path: file_hash(path) for path in src.rglob("*") if path.is_file()}
    stage.seed(src, dest)
    proof = stage.read(dest / "seed.json")
    assert proof["step"] == 21460 and proof["stop"] == 21524
    assert proof["all_files_hashed"] and len(proof["copied_files"]) == 173
    for name, digest in proof["copied_files"].items():
        assert file_hash(dest / name) == digest and not (src / name).samefile(dest / name)
    with pytest.raises(FileExistsError):
        stage.seed(src, dest)
    with pytest.raises(ValueError, match="independent"):
        stage.seed(src, src / "another")
    assert all(file_hash(path) == digest for path, digest in before.items())
    for i, path in enumerate(
        [
            epoch / "model.safetensors",
            ck / "rollback-ledger.json",
            dep / "consumed-rank031-pid123.jsonl",
            live / "optimizer_state_dict.pt",
        ]
    ):
        original = path.read_bytes()
        path.write_bytes(b"!!")
        with pytest.raises(ValueError):
            stage.seed(src, tmp_path / f"bad-{i}")
        assert not (tmp_path / f"bad-{i}/seed.json").exists()
        path.write_bytes(original)
    last_log = dep / "consumed-rank031-pid123.jsonl"
    last_log.unlink()
    last_log.symlink_to(live / "config.json")
    with pytest.raises(ValueError, match="invalid input"):
        stage.seed(src, tmp_path / "symlink")
