import json
import os
import sys
from pathlib import Path

import pytest
from epoch_order import learning_rate, pinned_schedule

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "beverin"))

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
