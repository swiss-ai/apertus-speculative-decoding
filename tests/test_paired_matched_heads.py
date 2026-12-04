import json
import runpy
from pathlib import Path

import pytest

from apertus_bench.eagle import checkpoint_manifest_sha256

RUNNER = Path(__file__).resolve().parents[1] / "experiments/system-70b/dspark-paired/run-paired.py"


def test_serving_uses_the_frozen_export_for_each_candidate(tmp_path):
    runner = runpy.run_path(str(RUNNER))
    heads = {}
    for arm in ("on-only", "mixed"):
        folder = tmp_path / arm
        folder.mkdir()
        (folder / "config.json").write_text("{}")
        weights = folder / "model.safetensors"
        weights.write_bytes(arm.encode())
        heads[arm] = {
            "path": str(folder),
            "checkpoint_sha256": checkpoint_manifest_sha256(folder, [weights]),
        }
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
    with pytest.raises(ValueError, match="duplicate head"):
        runner["candidate_heads"](pins, verify=True)
