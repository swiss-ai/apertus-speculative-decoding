import importlib
from pathlib import Path

import pytest

HERE = Path(__file__).parents[1] / "experiments/system-8b/dspark-tools"


@pytest.fixture
def smoke(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    return importlib.import_module("smoke")


def test_probes_and_classification(smoke):
    assert set(smoke.probes()) == {
        "auto",
        "empty",
        "default",
        "missing-description",
        "continuation",
        "required",
        "named",
    }
    history, _, _ = smoke.probes()["continuation"]
    assert history[-1]["tool_call_id"] == history[-2]["tool_calls"][0]["id"]
    assert smoke.classify(history[-2]["tool_calls"])
    assert not smoke.classify([])
    assert not smoke.classify([{"id": "a", "function": {"name": smoke.NAME, "arguments": "[]"}}])


def test_arms_match_runtime(smoke):
    paired = smoke.paired
    assert set(paired.ARMS) == {("plain", 0)} | {
        (head, k) for head in ("think-on", "think-off") for k in (3, 7)
    }
    for head, k in paired.ARMS:
        argv = paired.serve_command(head, k, 123)
        assert argv[argv.index("--tensor-parallel-size") + 1] == "1"
        assert ("--speculative-config" in argv) == bool(k)
