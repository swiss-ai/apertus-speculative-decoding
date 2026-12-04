import json
import runpy
from pathlib import Path

import pytest

from apertus_bench.dspark_paired_training import freeze_exports
from apertus_bench.eagle import checkpoint_manifest_sha256, sha256_file

RUNNER = Path(__file__).resolve().parents[1] / "experiments/system-70b/dspark-paired/run-paired.py"


def test_serving_uses_the_frozen_export_for_each_candidate(tmp_path):
    runner = runpy.run_path(str(RUNNER))
    target = runner["RUNTIME"].TARGET_REVISION
    for arm in ("on-only", "mixed"):
        folder = tmp_path / arm
        folder.mkdir()
        (folder / "config.json").write_text("{}")
        weights = folder / "model.safetensors"
        weights.write_bytes(arm.encode())
        off = int(arm == "mixed")
        receipt = {
            "arm": arm,
            "target_revision": target,
            "epochs_completed": 1,
            "dataset_manifest_sha256": "d" * 64,
            "heldout_split_sha256": "a" * 64,
            "checkpoint_sha256": checkpoint_manifest_sha256(folder, [weights]),
            "weight_file_sha256": sha256_file(weights),
            "actual_optimizer_steps": 2,
            "supervised_tokens": 10,
            "on_tokens": 10 - off,
            "off_tokens": off,
            "on_examples": 2 - off,
            "off_examples": off,
        }
        (folder / "training-receipt.json").write_text(json.dumps(receipt))
    heads = freeze_exports(tmp_path, target)
    pins = tmp_path / "candidate-heads.json"
    pins.write_text(json.dumps(heads))
    resolved = runner["candidate_heads"](pins, verify=True)
    for arm, entry in resolved.items():
        for k in (3, 7):
            config = runner["server_configs"](entry["path"])[k]
            spec = json.loads(
                config.serve_argv[config.serve_argv.index("--speculative-config") + 1]
            )
            assert spec["model"] == str(tmp_path / arm)
            assert spec["num_speculative_tokens"] == k

    (tmp_path / "mixed/model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="mixed weights"):
        runner["candidate_heads"](pins, verify=True)
    heads["mixed"] = heads["on-only"]
    pins.write_text(json.dumps(heads))
    with pytest.raises(ValueError, match="differ from frozen exports"):
        runner["candidate_heads"](pins, verify=True)
    receipt_path = tmp_path / "mixed/training-receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["on_tokens"] += 1
    receipt["supervised_tokens"] += 1
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="supervised_tokens"):
        freeze_exports(tmp_path, target)
    receipt["on_tokens"] -= 1
    receipt["supervised_tokens"] -= 1
    receipt["actual_optimizer_steps"] += 1
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="actual_optimizer_steps"):
        freeze_exports(tmp_path, target)
