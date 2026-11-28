import runpy
from pathlib import Path

import pytest

score = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "experiments/chonk-rollout/oracle.py")
)["score"]


def test_future_switch_cost_and_per_rank_budget():
    def price(ms, bytes_):
        return {"wall_ms": ms, "peak_bytes": bytes_}

    def step(from_replay, from_snapshot):
        return {
            "draft_lengths": [3, 3],
            "accepted_drafts": [0, 3],
            "prices": {"replay": from_replay, "snapshot": from_snapshot},
        }

    replay = price(10, [70, 80])
    group = {
        "split": "held-out",
        "group": 1,
        "repeat": 0,
        "drafter": "stale",
        "baseline": "tuned-replay-adaptive-k",
        "correctness_passed": True,
        "budget_bytes": [100, 100],
        "outside_steps_ms": 5,
        "outside_peak_bytes": [100, 0],
        "steps": [
            step({"replay": replay, "snapshot": price(2, [75, 91])}, {}),
            step(
                {"replay": replay, "snapshot": price(1, [99, 100])},
                {"replay": price(23, [99, 99]), "snapshot": price(0, [75, 101])},
            ),
        ],
    }
    result = score(group)
    # The cheapest first step both forces an expensive conversion and loses one slot on rank 1.
    assert result["replay_group_ms"] == 25
    assert result["oracle_group_ms"] == 16
    assert result["snapshot_steps"] == 1
    assert result["oracle_peak_bytes"] == [100, 100]
    assert result["replay_peak_bytes"] == [100, 80]
    with pytest.raises(ValueError, match="held-out"):
        score({**group, "split": "train"})
    with pytest.raises(ValueError, match="correctness"):
        score({**group, "correctness_passed": False})
    with pytest.raises(ValueError, match="reference"):
        score({**group, "budget_bytes": [69, 100], "outside_peak_bytes": [0, 0]})
    with pytest.raises(ValueError, match="unprofiled interval"):
        score({**group, "outside_peak_bytes": [100, 101]})
