"""Exercise the scheduler, live checkpoint and cumulative receipt checks on tiny files."""

import json
import sys
from pathlib import Path

import pytest
from epoch_order import learning_rate, pinned_schedule
from pilot_gate import file_hash
from ten_dependency import forecast, resolve
from ten_preflight import verify_resume

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "beverin"))

import pilot_receipts  # noqa: E402
from epoch_results import CHECKPOINT_FILES  # noqa: E402


def save(folder, name, obj):
    path = folder / name
    path.write_text(json.dumps(obj))
    return file_hash(path)


def checkpoint(run, job, step):
    plan = pinned_schedule()
    dep = run / "deployments" / job
    live = run / "checkpoints/0"
    dep.mkdir(parents=True)
    live.mkdir(parents=True)
    length = plan["updates_per_epoch"]
    state = {"epoch": (step - 1) // length, "local_step": step % length, "global_step": step}
    for name in CHECKPOINT_FILES:
        save(live, name, state if name == "training_state.json" else {})
    marker = {
        **state,
        "job_id": job,
        "world_size": 32,
        "finite": True,
        "learning_rates": [learning_rate(plan, step)] * 2,
        "files": {n: (live / n).stat().st_size for n in CHECKPOINT_FILES},
    }
    save(live, "verified-finite.json", marker)
    scan = {
        "verified_finite_marker": marker,
        "finite": True,
        "checkpoint": str(live),
        "sha256": {n: file_hash(live / n) for n in CHECKPOINT_FILES},
    }
    if job != "818837":
        scan["scan_job_id"] = job
    digest = save(dep, "finiteness-scan.json", scan)
    audit = {
        "job_id": job,
        "run_id": run.name,
        "status": "ok",
        "errors": [],
        "return_code": 0,
        "final_state": state,
    }
    save(dep, "job-audit.json", audit)
    return dep, live, digest


def counts(step):
    return dict(
        verified_rank_updates=32 * step, off_examples=0, off_tokens=0, off_sampled_anchors=0
    )


def test_pilot_resume(tmp_path):
    dep, live, digest = checkpoint(tmp_path, "818837", 640)
    receipt = dict(
        job_id=dep.name,
        global_step=640,
        requested_stop_reached=True,
        scan_sha256=digest,
        **counts(640),
    )
    save(dep, "pilot-receipts.json", receipt)

    def check(*, full=True, step=640, stop=6824, pin=digest):
        return verify_resume(tmp_path, dep.name, step, stop, pin, full=full)

    assert check()["all_files_hashed"]
    assert check(full=False)["learning_rates"] == [0.0003 * (640 / 1125)] * 2
    for invalid in (0, 639, 640, 11257, 112570, 112571):
        with pytest.raises(ValueError, match="range"):
            check(stop=invalid)
    with pytest.raises(ValueError, match="digest"):
        check(pin="0" * 64)
    with pytest.raises(ValueError, match="checkpoint state"):
        check(step=641)
    for name in ("model.safetensors", "optimizer_state_dict.pt", "scheduler_state_dict.pt"):
        (live / name).write_text("[]")
        with pytest.raises(ValueError, match="digest"):
            check()
        (live / name).write_text("{}")
    save(dep, "pilot-receipts.json", dict(receipt, verified_rank_updates=20479))
    with pytest.raises(ValueError, match="receipts"):
        check()


def test_continuation_audits_all_ranks_through_actual_stop(tmp_path, monkeypatch):
    dep, live, digest = checkpoint(tmp_path, "999999", 6800)
    save(dep, "initial-training-state.json", {"global_step": 640, "epoch": 0, "local_step": 640})
    (dep / "repo-revision.txt").write_text("rev")
    (dep / "launch.sbatch").write_text(
        f"export RUN_ID={tmp_path.name}\nexport DSPARK_TEN_EPOCH=1\n"
        "export DSPARK_TEN_PILOT=0\nexport EPOCHS=10\nexport NODES=16\n"
        "export BEVERIN_SEGMENT_STEPS=6824\n"
    )
    proof = {
        "job_id": dep.name,
        "payload_sha256": "payload",
        "revision": "rev",
        "smoke": {"complete": True},
        "launch_sha256": file_hash(dep / "launch.sbatch"),
    }
    save(dep, "runtime-admission.json", proof)
    monkeypatch.setenv("DSPARK_TEN_PAYLOAD", "payload")
    monkeypatch.setenv("DSPARK_TEN_PILOT", "0")
    monkeypatch.setenv("DSPARK_TEN_FROM", "640")
    monkeypatch.setenv("BEVERIN_SEGMENT_STEPS", "6824")

    def audit(deployments, packs, step, schedule):
        assert step == 6800 and deployments == dep.parent and schedule == pinned_schedule()
        return counts(step)

    monkeypatch.setattr(pilot_receipts, "audit_consumption", audit)
    pilot_receipts.verify_segment(live, dep, tmp_path / "packs")
    receipt = json.loads((dep / "segment-receipts.json").read_text())
    assert receipt["initial_step"] == 640 and not receipt["requested_stop_reached"]
    pin = proof["launch_sha256"]
    step, scan_hash = resolve(tmp_path, dep.name, pin, 11176)
    assert (step, scan_hash) == (6800, digest)
    assert verify_resume(tmp_path, dep.name, step, 11176, scan_hash, full=True)["step"] == 6800
    with pytest.raises(ValueError, match="batch script"):
        resolve(tmp_path, dep.name, "0" * 64, 11176)
    with pytest.raises(ValueError, match="predecessor evidence"):
        resolve(tmp_path, dep.name, pin, 11257)
    save(dep, "segment-receipts.json", dict(receipt, requested_stop_reached=True))
    with pytest.raises(ValueError, match="predecessor evidence"):
        resolve(tmp_path, dep.name, pin, 11176)
    save(dep, "segment-receipts.json", receipt)
    launch = dep / "launch.sbatch"
    launch.write_text(launch.read_text().replace("6824", "11176"))
    with pytest.raises(ValueError, match="validation timing"):
        forecast(launch.read_bytes(), file_hash(launch), tmp_path.name)
    save(dep, "job-audit.json", {"job_id": "another job"})
    with pytest.raises(ValueError, match="audited checkpoint"):
        verify_resume(tmp_path, dep.name, 6800, 11176, digest, full=False)
