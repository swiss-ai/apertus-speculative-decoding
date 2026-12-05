import json
import runpy
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


@pytest.fixture
def certifier(monkeypatch):
    beverin = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(beverin.parent / "train/thinking-on"))
    module = runpy.run_path(str(beverin / "teacher-certify.py"))
    return module["run"], module["certify"]


def test_existing_rows_without_final_context_are_incomplete(certifier, tmp_path):
    run, certify = certifier
    part = tmp_path / "part-000.jsonl"
    reference = tmp_path / "runtime-sha256.txt"
    ready = tmp_path / "READY.json"
    ready.write_text('{"job":"101"}')
    with pytest.raises(ValueError, match="PILOT_COMPLETE.json is missing"):
        run(part, tmp_path, "101", reference, verify_only=True)
    with (
        patch.dict(certify.__globals__, verify_ready=Mock(return_value={"job": "101"})),
        pytest.raises(ValueError, match="native context check is missing"),
    ):
        certify(part, tmp_path, "101", reference)
    assert ready.read_text() == '{"job":"101"}'


def test_read_only_attestation_checks_existing_bytes(certifier, tmp_path):
    run, _ = certifier
    part = tmp_path / "part-000.jsonl"
    reference = tmp_path / "runtime-sha256.txt"
    receipt = {"job": "101", "native_context_sha256": "expected"}
    with patch.dict(run.__globals__, certify=Mock(return_value=receipt)):
        run(part, tmp_path, "101", reference, verify_only=False)
        path = tmp_path / "PILOT_COMPLETE.json"
        assert json.loads(path.read_text()) == receipt
        run(part, tmp_path, "101", reference, verify_only=True)
        changed = '{"job":"102","native_context_sha256":"expected"}'
        path.write_text(changed)
        with pytest.raises(ValueError, match="Pilot evidence differs"):
            run(part, tmp_path, "101", reference, verify_only=True)
        assert path.read_text() == changed
