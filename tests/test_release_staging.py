import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools/release/stage_manifest.py"


def test_stage_verifies_every_file_before_exposing_the_directory(tmp_path):
    source = tmp_path / "weights"
    source.write_bytes(b"frozen")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    output = tmp_path / "stage" / "head"
    command = [sys.executable, SCRIPT, "--manifest", manifest, output]
    entries = [
        {"path": "model.safetensors", "source": f"clariden:{source}", "sha256": digest},
        {"path": "configs/config.json", "source": f"clariden:{source}", "sha256": "0" * 64},
    ]
    manifest.write_text(json.dumps({"files": entries}))
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert not output.exists()

    entries[1]["sha256"] = digest
    manifest.write_text(json.dumps({"files": entries}))
    subprocess.run(command, check=True)
    assert (output / "SHA256SUMS").read_text().splitlines() == [
        f"{digest}  configs/config.json", f"{digest}  model.safetensors",
    ]
    assert subprocess.run(command, capture_output=True).returncode != 0
