import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/qwen-feedback"))
from replay import Trace, allocate, exposure, replay  # noqa: E402


def test_only_observed_tokens_update_history():
    assert exposure(7, 8, 2) == (2, 2)
    assert exposure(1, 8, 3) == (1, 2)
    assert exposure(1, 1, 3) == (1, 1)
    assert exposure(0, 8, 0) == (0, 0)


def test_competing_prefixes_and_fixed_budget():
    logits = np.array([[5.0] * 7, [-5.0] * 7])
    assert allocate(logits, 2).tolist() == [4, 0]
    q = [
        Trace(
            str(i),
            "chat",
            logits[i : i + 1].repeat(8, axis=0),
            np.minimum(np.arange(8, 0, -1), 7) if i == 0 else np.zeros(8, dtype=int),
        )
        for i in range(2)
    ]
    for arm in ("history", "confidence", "combined", "uniform"):
        r = replay(q, 2, 2, arm, np.zeros(7))
        assert r["tokens"] == 16
        assert r["draft_slots"] == 2 * r["request_steps"]
    assert replay(q, 2, 2, "confidence", np.zeros(7)) == replay(q, 2, 2, "combined", np.zeros(7), 0)
