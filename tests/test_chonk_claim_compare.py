"""Validate paired prompt weighting of independent claim reward and box outcomes."""

import runpy
from pathlib import Path

from pytest import approx

CONTRAST = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "experiments/chonk-rollout/claim-check/contrast.py")
)["contrast"]


def test_repeated_draws_cluster_by_prompt_and_preserve_distinct_score_definitions():
    cells = []
    for arm in ("snapshot", "recover"):
        for _ in range(2):
            by_prompt = {
                str(i): {
                    "requests": 16,
                    "official_claim_shaped_correct": 10 if arm == "snapshot" else 8,
                    "official_claim_unshaped_correct": 11,
                    "boxed_correct": 15 if arm == "recover" else 12,
                }
                for i in (0, 1)
            }
            totals = {k: sum(d[k] for d in by_prompt.values()) for k in by_prompt["0"]}
            cells.append({"arm": arm, "round": 6, "by_prompt": by_prompt, "totals": totals})
    result = CONTRAST(cells)
    assert result["draws_per_prompt_per_arm"] == 32
    assert result["unique_prompts"] == 2
    assert result["metrics"]["official_claim_shaped_correct"]["prompt_bootstrap_95pct"] == approx(
        [-0.125, -0.125]
    )
    assert result["metrics"]["official_claim_unshaped_correct"]["recover_minus_snapshot"] == 0
    assert result["metrics"]["boxed_correct"]["recover_minus_snapshot"] == 3 / 16
