import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from epoch_order import SCHEDULE, learning_rate, pinned_schedule
from pilot_gate import file_hash
from ten_dependency import forecast, resolve
from ten_preflight import RECOVERY, verify_pending_final, verify_refusal

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "beverin"))

import pilot_receipts  # noqa: E402
from audit_train import audit  # noqa: E402
from checkpoint_ring import _marker  # noqa: E402
from epoch_results import (  # noqa: E402
    METRICS,
    checked_validation,
    completion,
    record_validation,
)


def test_reads_actual_thinking_on_validation(tmp_path, monkeypatch):
    raw = (
        Path(__file__).resolve().parents[4]
        / "results/70b/dspark/thinking-data-20261204/recovery/816014/val_metrics.json"
    ).read_bytes()
    assert set(json.loads(raw)) == METRICS
    folder = save_epoch(tmp_path, 0)
    (folder / "val_metrics.json").write_bytes(raw)
    monkeypatch.setenv("SLURM_JOB_ID", "816014")
    record_validation(folder, 0)
    item = checked_validation(folder, 0, pinned_schedule(), check_weights=True)
    assert item["sha256"]["val_metrics.json"] == (
        "22296b31010d823ad131ff26ca62ff7b463eab5d3f61a45a5e9df28c2e8ab046"
    )


def save_epoch(root, index):
    folder = root / "epochs" / f"epoch-{index}"
    folder.mkdir(parents=True)
    plan = pinned_schedule()
    step = (index + 1) * plan["updates_per_epoch"]
    state = {"epoch": index, "global_step": step, "local_step": 0}
    (folder / "training_state.json").write_text(json.dumps(state))
    (folder / "model.safetensors").write_text(f"saved-{index}")
    (folder / "config.json").write_text("{}")
    finite = {
        **state,
        "world_size": 32,
        "learning_rates": [learning_rate(plan, step)] * 2,
        "finite": True,
        "files": {p.name: p.stat().st_size for p in folder.iterdir()},
    }
    (folder / "verified-finite.json").write_text(json.dumps(finite))
    current = root / "0"
    current.mkdir(exist_ok=True)
    for path in folder.iterdir():
        (current / path.name).unlink(missing_ok=True)
        os.link(path, current / path.name)
    (folder / "val_metrics.json").write_text(json.dumps(dict.fromkeys(METRICS, index / 10)))
    return folder


def test_dependency_across_validation_requires_prior_archive_and_full_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    folder = save_epoch(tmp_path / "checkpoints", 0)
    record_validation(folder, 0)
    pin = file_hash(folder / "validation.json")
    dep = tmp_path / "deployments/102"
    dep.mkdir(parents=True)
    batch = (
        f"export RUN_ID={tmp_path.name}\nexport DSPARK_TEN_EPOCH=1\n"
        "export DSPARK_TEN_PILOT=0\nexport EPOCHS=10\nexport NODES=16\n"
        "export BEVERIN_SEGMENT_STEPS=21467\n"
    ).encode()
    script = dep / "launch.sbatch"
    script.write_bytes(batch)
    digest = file_hash(script)
    assert forecast(batch, digest, tmp_path, validation_hash=pin) == (21467, 25574, "24:00:00")
    with pytest.raises(ValueError, match="validation timing"):
        forecast(batch, digest, tmp_path)
    with pytest.raises(ValueError, match="validation digest"):
        forecast(batch, digest, tmp_path, validation_hash="0" * 64)
    for step in (6824, 11176, 108625):
        script.write_bytes(batch.replace(b"21467", str(step).encode()))
        with pytest.raises(ValueError):
            forecast(script.read_bytes(), file_hash(script), tmp_path, validation_hash=pin)
    script.write_bytes(batch)
    proof = {"job_id": dep.name, "launch_sha256": digest}
    (dep / "runtime-admission.json").write_text(json.dumps(proof))
    (dep / "initial-training-state.json").write_text('{"global_step":15283}')
    receipt = {
        "job_id": dep.name,
        "initial_step": 15283,
        "global_step": 21467,
        "requested_stop_reached": True,
        "scan_sha256": "a" * 64,
    }
    path = dep / "segment-receipts.json"
    path.write_text(json.dumps(receipt))
    assert resolve(tmp_path, dep.name, digest, 25574, validation_hash=pin) == (21467, "a" * 64)
    path.write_text(json.dumps(dict(receipt, global_step=21466, requested_stop_reached=False)))
    with pytest.raises(ValueError, match="predecessor evidence"):
        resolve(tmp_path, dep.name, digest, 25574, validation_hash=pin)
    path.write_text(json.dumps(receipt))
    # Same size, different contents. Only the allocation should hash the weights.
    (folder / "model.safetensors").write_text("saved-X")
    assert forecast(batch, digest, tmp_path, validation_hash=pin)[1] == 25574
    with pytest.raises(ValueError, match="stale"):
        resolve(tmp_path, dep.name, digest, 25574, validation_hash=pin)


def test_revised_windows_allow_only_the_budgeted_early_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "110")
    plan = pinned_schedule()
    table = SCHEDULE.with_name("remaining_budget.tsv")
    with table.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [int(row["allocation"]) for row in rows] == list(range(6, 25))
    assert [int(r["validate_epoch"]) for r in rows if r["validate_epoch"]] == list(range(2, 11))
    dep = tmp_path / "deployments/111"
    dep.mkdir(parents=True)
    last = 21460
    for index, row in enumerate(rows):
        start, end = int(row["prior_global_step"]), int(row["last_update"])
        assert last == start == int(row["first_update"]) - 1
        assert end - start == int(row["updates"])
        assert float(row["first_update_lr"]) == learning_rate(plan, start)
        assert divmod(start, 11257) == (
            int(row["start_epoch_index"]),
            int(row["skip_local_updates"]),
        )
        last = end
        validation = int(row["validate_epoch"] or 0)
        margin = int(row["max_early_updates"])
        assert margin == (44 if 3 <= validation <= 9 else 0)
        seconds = 6000 + (end - start + margin) * 13.4 + (27000 if validation else 0)
        hours = (int(row["budget_minutes"]) + 59) // 60
        assert seconds <= hours * 3600 <= 86400
        script = dep / "launch.sbatch"
        script.write_text(
            f"export RUN_ID={tmp_path.name}\nexport DSPARK_TEN_EPOCH=1\n"
            "export DSPARK_TEN_PILOT=0\nexport EPOCHS=10\nexport NODES=16\n"
            f"export BEVERIN_SEGMENT_STEPS={start}\n"
        )
        digest = file_hash(script)
        if validation == 10:
            with pytest.raises(ValueError):
                forecast(script.read_bytes(), digest, tmp_path)
            continue
        pin = None
        if validation:
            folder = save_epoch(tmp_path / "checkpoints", validation - 2)
            record_validation(folder, validation - 2)
            pin = file_hash(folder / "validation.json")
        assert forecast(script.read_bytes(), digest, tmp_path, validation_hash=pin) == (
            start,
            end,
            f"{hours:02d}:00:00",
        )
        if not margin:
            continue
        proof = {"job_id": dep.name, "launch_sha256": digest}
        (dep / "runtime-admission.json").write_text(json.dumps(proof))
        initial = int(rows[index - 1]["prior_global_step"])
        (dep / "initial-training-state.json").write_text(json.dumps({"global_step": initial}))
        for gap in (0, 7, 44, 45):
            receipt = {
                "job_id": dep.name,
                "initial_step": initial,
                "global_step": start - gap,
                "requested_stop_reached": not gap,
                "scan_sha256": "a" * 64,
            }
            (dep / "segment-receipts.json").write_text(json.dumps(receipt))
            if gap > margin:
                with pytest.raises(ValueError, match="predecessor evidence"):
                    resolve(tmp_path, dep.name, digest, end, validation_hash=pin)
            else:
                result = resolve(tmp_path, dep.name, digest, end, validation_hash=pin)
                assert result == (start - gap, "a" * 64)
    assert last == plan["total_updates"]


def test_ten_archives_required_and_validated(tmp_path, monkeypatch):
    plan = pinned_schedule()
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    for index in range(10):
        folder = save_epoch(tmp_path, index)
        record_validation(folder, index)
        if index == 8:
            with pytest.raises(FileNotFoundError):
                completion(tmp_path, plan)
    result = completion(tmp_path, plan)
    assert result["global_step"] == 112570
    assert result["validation"]["loss_epoch"] == 0.9
    with pytest.raises(ValueError, match="duplicate"):
        record_validation(folder, 9)
    (folder / "model.safetensors").write_text("alter-9")
    with pytest.raises(ValueError, match="stale"):
        completion(tmp_path, plan)


def test_validation_is_unique_finite_and_matches_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    folder = save_epoch(tmp_path, 0)
    output = folder / "val_metrics.json"
    actual = output.read_bytes()
    for invalid in ({"loss_epoch": 1}, dict.fromkeys(METRICS, float("inf"))):
        output.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="held-out"):
            record_validation(folder, 0)
    output.write_bytes(actual)
    record_validation(folder, 0)
    output.write_text(json.dumps(dict.fromkeys(METRICS, 0.9)))
    with pytest.raises(ValueError, match="stale"):
        checked_validation(folder, 0, pinned_schedule(), check_weights=False)


def test_final_recovery_requires_all_training_and_missing_last_validation(tmp_path, monkeypatch):
    run = tmp_path / "runs/ten"
    dep = run / "deployments/102"
    dep.mkdir(parents=True)
    root = run / "checkpoints"
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    monkeypatch.setenv("DSPARK_TEN_EPOCH", "1")
    for epoch in range(9):
        record_validation(save_epoch(root, epoch), epoch)
    last = save_epoch(root, 9)
    live = root / "0"
    path = live / "verified-finite.json"
    for name in ("optimizer_state_dict.pt", "scheduler_state_dict.pt"):
        (live / name).write_bytes(b"saved")
    trainer = SimpleNamespace(
        global_step=112570, optimizers=[SimpleNamespace(param_groups=[{"lr": 0.0}])] * 2
    )
    marker = dict(_marker(trainer, 9, 0, live), world_size=32)
    assert "sha256" not in _marker(SimpleNamespace(global_step=11257), 0, 0, live)
    path.write_text(json.dumps(marker))
    pin = file_hash(path)
    with pytest.raises(ValueError, match="no pending"):
        verify_pending_final(run, "101", pin)
    (last / "val_metrics.json").unlink()
    (live / "val_metrics.json").write_text('{"loss_epoch":')
    with pytest.raises(ValueError, match="no pending"):
        verify_pending_final(run, "101", pin)
    (live / "val_metrics.json").unlink()
    with pytest.raises(ValueError, match="active checkpoint"):
        verify_pending_final(run, "100", pin)
    with pytest.raises(ValueError, match="no pending"):
        verify_pending_final(run, "101", "0" * 64)
    assert verify_pending_final(run, "101", pin)["step"] == 112570
    monkeypatch.setenv("SLURM_JOB_ID", "102")
    monkeypatch.setenv("DSPARK_TEN_PREVIOUS", "101")
    monkeypatch.setenv("DSPARK_TEN_FINAL_MARKER", pin)
    # A same-size change before the restart would pass a before/after comparison alone.
    (live / "optimizer_state_dict.pt").write_bytes(b"other")
    assert audit(tmp_path, "ten", "102", "start") == 0
    changed = json.loads((dep / "before-validation.json").read_text())
    scan = dep / "before-validation-scan.json"
    scan.write_text(json.dumps(dict(changed, scan_job_id="102")))
    with pytest.raises(ValueError, match="unverified"):
        pilot_receipts.verify_pending_scan(live, dep, tmp_path / "packs")
    (live / "optimizer_state_dict.pt").write_bytes(b"saved")
    assert audit(tmp_path, "ten", "102", "start") == 0
    before = json.loads((dep / "before-validation.json").read_text())
    scan.write_text(json.dumps(dict(before, scan_job_id="101")))
    with pytest.raises(ValueError, match="unverified"):
        pilot_receipts.verify_pending_scan(live, dep, tmp_path / "packs")
    scan.write_text(json.dumps(dict(before, scan_job_id="102")))
    (dep / "before-validation.json").write_text("{}")
    with pytest.raises(ValueError, match="unverified"):
        pilot_receipts.verify_pending_scan(live, dep, tmp_path / "packs")
    (dep / "before-validation.json").write_text(json.dumps(before))
    totals = dict(
        verified_rank_updates=3602239,
        on_examples=13781500,
        on_tokens=21003176730,
        off_examples=0,
        off_tokens=0,
        off_sampled_anchors=0,
    )
    monkeypatch.setattr(pilot_receipts, "audit_consumption", lambda *args: totals)
    with pytest.raises(ValueError, match="incomplete training"):
        pilot_receipts.verify_pending_scan(live, dep, tmp_path / "packs")
    totals["verified_rank_updates"] += 1
    pilot_receipts.verify_pending_scan(live, dep, tmp_path / "packs")
    assert json.loads((dep / "before-validation-receipts.json").read_text()) == totals
    (last / "validation.json").write_text("{}")
    with pytest.raises(ValueError, match="no pending"):
        verify_pending_final(run, "101", pin)


@pytest.mark.parametrize(
    "issue",
    [
        None,
        "missing",
        "wrong_epoch",
        "old_job",
        "duplicate",
        "stale",
        "weights",
        "optimizer",
        "no_scan",
        "old_scan",
        "unidentified_scan",
        "advanced",
        "receipt",
        "prior_epoch",
        "wrong_hash",
        "failed",
    ],
)
def test_final_validation_only(tmp_path, monkeypatch, issue):
    monkeypatch.setenv("DSPARK_TEN_EPOCH", "1")
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    run = tmp_path / "runs/ten"
    job = run / "deployments/102"
    job.mkdir(parents=True)
    (run / "logs").mkdir()
    root = run / "checkpoints"
    for epoch in range(9):
        record_validation(save_epoch(root, epoch), epoch)
    last = save_epoch(root, 9)
    live = root / "0"
    marker_path = live / "verified-finite.json"
    marker = json.loads(marker_path.read_text())
    for name in ("optimizer_state_dict.pt", "scheduler_state_dict.pt"):
        (live / name).write_bytes(b"saved")
        marker["files"][name] = 5
    marker_path.write_text(json.dumps(marker))
    val = last / "val_metrics.json"
    metrics = json.loads(val.read_text())
    val.unlink()
    if issue != "old_job":
        monkeypatch.setenv("SLURM_JOB_ID", "102")
    assert audit(tmp_path, "ten", "102", "start") == 0
    val.write_text(json.dumps(metrics))
    if issue != "missing":
        record_validation(last, 9)
    scan = json.loads((job / "before-validation.json").read_text())
    if issue != "unidentified_scan":
        scan["scan_job_id"] = "101" if issue == "old_scan" else job.name
    if issue == "wrong_hash":
        scan["sha256"]["model.safetensors"] = "a" * 64
    if issue != "no_scan":
        (job / "finiteness-scan.json").write_text(json.dumps(scan))
    saved = json.loads((live / "training_state.json").read_text())
    resumed = {
        "saved": saved,
        "epoch": 9 if issue == "wrong_epoch" else 10,
        "skip_local_steps": 0,
        "global_step": 112570,
    }
    event = "BEVERIN_EPOCH_VALIDATION " + json.dumps({"epoch": 9, "metrics": metrics})
    lines = [
        "BEVERIN_MULTI_EPOCH_RESUME " + json.dumps(resumed),
        'BEVERIN_PENDING_VALIDATION {"epoch": 9}',
        event,
    ]
    if issue == "duplicate":
        lines.append(event)
    if issue == "advanced":
        advanced = {**saved, "global_step": 112571, "epoch": 10, "local_step": 1}
        (live / "training_state.json").write_text(json.dumps(advanced))
        marker_path.write_text(json.dumps({**marker, **advanced}))
        lines.append("Checkpoint saved to checkpoints/0")
    if issue == "weights":
        (live / "model.safetensors").write_text("alter-9")
    if issue == "optimizer":
        (live / "optimizer_state_dict.pt").write_bytes(b"other")
    if issue == "receipt":
        (job / "consumed-rank001-pid333.jsonl").write_text("{}")
    if issue == "prior_epoch":
        (root / "epochs/epoch-4/val_metrics.json").unlink()
    if issue == "stale":
        val.write_text(json.dumps({**metrics, "loss_epoch": 0.123}))
    (run / "logs/train-102-node0.log").write_text("\n".join(lines))
    rc = audit(tmp_path, "ten", "102", "finish", return_code=int(issue == "failed"))
    assert rc == int(issue is not None)
    report = json.loads((job / "job-audit.json").read_text())
    if issue == "advanced":
        assert any("unexpected activity" in err for err in report["errors"])
    assert report["validation_only"] is (issue is None)
    assert (job / "ten-epoch-complete.json").is_file() is (issue is None)
    if issue is None:
        with pytest.raises(ValueError, match="already"):
            audit(tmp_path, "ten", "102", "start")


@pytest.mark.parametrize("tree", [".", RECOVERY])
def test_retry_refused_validation_checks_prior_receipt_and_no_start(tmp_path, monkeypatch, tree):
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    run = tmp_path / tree / "training/runs/run"
    folder = save_epoch(run / "checkpoints", 0)
    record_validation(folder, 0)
    parent = run / "deployments/102"
    parent.mkdir(parents=True)
    batch = (
        "export RUN_ID=run\nexport DSPARK_TEN_EPOCH=1\n"
        "export DSPARK_TEN_PILOT=0\nexport EPOCHS=10\nexport NODES=16\n"
    )
    script = parent / "launch.sbatch"
    script.write_text(batch + "export BEVERIN_SEGMENT_STEPS=21467\n")
    proof = {"job_id": "102", "launch_sha256": file_hash(script)}
    admission = parent / "runtime-admission.json"
    admission.write_text(json.dumps(proof))
    initial = parent / "initial-training-state.json"
    initial.write_text('{"global_step":15283}')
    receipt = {
        "job_id": "102",
        "initial_step": 15283,
        "global_step": 21380,
        "requested_stop_reached": False,
        "scan_sha256": "a" * 64,
    }
    (parent / "segment-receipts.json").write_text(json.dumps(receipt))
    sub = tmp_path / "after-102"
    sub.mkdir()
    submitted = sub / "original.sbatch"
    submitted.write_text(
        batch
        + "export BEVERIN_SEGMENT_STEPS=25574\nexport DSPARK_TEN_PREVIOUS=102\n"
        + f"export DSPARK_TEN_PARENT_SCRIPT={file_hash(script)}\n"
        + "export DSPARK_TEN_LAST_VALIDATION="
        + file_hash(folder / "validation.json")
        + "\n"
    )
    args = {
        "argv": ["sbatch", "--dependency=afterok:102", str(submitted)],
        "tag": "one",
        "script_sha256": file_hash(submitted),
    }
    (sub / "sbatch-argv.json").write_text(json.dumps(args))
    result = {"tag": "one", "returncode": 0, "stdout": "103\n"}
    (sub / "sbatch-result.json").write_text(json.dumps(result))
    logs = tmp_path / tree / "training/logs"
    logs.mkdir()
    log = logs / "dspark-70b-run-103.out"
    log.write_text("ValueError: predecessor evidence does not match the dependency\n")

    def check(step=21380, stop=25400, full=True, pending_script=None):
        verify_refusal(run, "102", step, stop, "103", full=full, pending_script=pending_script)

    check()
    check(full=False)
    check(stop=25487)
    for step, stop in [
        (21467, 25400),
        (21379, 25400),
        (21380, 22000),
        (21380, 25488),
        (21380, 25574),
    ]:
        with pytest.raises(ValueError):
            check(step, stop)
    for bad in (dict(proof, job_id="999"), dict(proof, launch_sha256="a" * 64)):
        admission.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="predecessor evidence"):
            check()
    admission.write_text(json.dumps(proof))
    initial.write_text('{"global_step":15282}')
    with pytest.raises(ValueError, match="predecessor evidence"):
        check()
    initial.write_text('{"global_step":15283}')
    rejected = run / "deployments/103"
    rejected.mkdir()
    with pytest.raises(ValueError):
        check()
    pin = args["script_sha256"]
    with pytest.raises(ValueError):
        check(pending_script=pin)
    rejected.rmdir()
    log.unlink()
    check(pending_script=pin, full=False)
    for row in (b"103|PENDING|0|0", b"103|CANCELLED|16|0", b"104|CANCELLED|0|0"):
        monkeypatch.setattr("subprocess.check_output", lambda cmd, row=row: row)
        with pytest.raises(ValueError, match="never started"):
            check(pending_script=pin)
    monkeypatch.setattr("subprocess.check_output", lambda cmd: b"103|CANCELLED by 1001|0|0\n")
    check(pending_script=pin)
    with pytest.raises(ValueError, match="pending validation script"):
        check(pending_script="0" * 64)
    with pytest.raises(ValueError, match="early predecessor stop"):
        check(stop=25574, pending_script=pin)
    log.write_text("unrelated failure")
    with pytest.raises(ValueError):
        check()
    with pytest.raises(ValueError):
        check(pending_script=pin)
    log.write_text("ValueError: predecessor evidence does not match the dependency\n")
    (sub / "sbatch-result.json").write_text(json.dumps(dict(result, stdout="104\n")))
    with pytest.raises(ValueError):
        check()
    (sub / "sbatch-result.json").write_text(json.dumps(result))
    (folder / "model.safetensors").write_text("saved-X")
    check(full=False)
    with pytest.raises(ValueError, match="stale"):
        check()
    submitted.write_text("wrong script")
    with pytest.raises(ValueError, match="batch script"):
        check()
