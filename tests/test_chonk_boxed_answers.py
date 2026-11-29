import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "experiments/chonk-rollout/answer-check/score.py"
SPEC = importlib.util.spec_from_file_location("chonk_answer_score", SCRIPT)
score = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(score)


def test_last_integer_box_handles_truncation_and_formatting():
    assert score.last_box(r"a \boxed{3} then \boxed { +004 }", 4) == "correct"
    assert score.last_box(r"\boxed{4} then \boxed{", 4) == "invalid_box"
    assert score.last_box(r"\boxed{\frac{4}{1}}", 4) == "invalid_box"
    assert score.last_box(r"\boxed{-4}", 4) == "different_integer"
    assert score.last_box("4", 4) == "no_box"
