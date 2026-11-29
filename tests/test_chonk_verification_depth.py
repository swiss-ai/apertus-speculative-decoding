import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).parents[1] / "experiments/chonk-rollout/adaptive-v028/verify_depth.py"
spec = importlib.util.spec_from_file_location("verify_depth", path)
depth_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(depth_report)


def test_reconciles_each_scheduled_depth_and_rejects_inconsistent_totals(tmp_path):
    before = tmp_path / "before.prom"
    before.write_text("")
    after = tmp_path / "after.prom"
    sample = (
        'vllm:spec_decode_num_drafts_total{engine="0"} 5\n'
        'vllm:spec_decode_num_draft_tokens_total{engine="0"} 8\n'
        'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 5\n'
    )
    for i, (a, b) in enumerate([(5, 3), (3, 2)]):
        sample += f'vllm:spec_decode_num_draft_tokens_per_pos_total{{position="{i}"}} {a}\n'
        sample += f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}} {b}\n'
    after.write_text(sample)
    report = depth_report.report(before, after, 2)
    assert report["verified_depth_histogram"] == [0, 2, 3]
    assert report["accepted_depth_histogram"] == [2, 1, 2]
    after.write_text(sample.replace('engine="0"} 8', 'engine="0"} 7'))
    with pytest.raises(ValueError, match="disagree"):
        depth_report.report(before, after, 2)
