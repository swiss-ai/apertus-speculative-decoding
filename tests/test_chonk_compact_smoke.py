import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

path = (
    Path(__file__).resolve().parents[1] / "experiments/chonk-rollout/compact-v028/greedy_smoke.py"
)
spec = importlib.util.spec_from_file_location("greedy_smoke", path)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_counter_aggregation_preserves_dp_replica_and_draft_position():
    metrics = "\n".join(
        [
            f'vllm:spec_decode_num_drafts_total{{engine="{rank}"}} 9.0\n'
            f'vllm:spec_decode_num_draft_tokens_total{{engine="{rank}"}} 27.0\n'
            f'vllm:spec_decode_num_accepted_tokens_total{{engine="{rank}"}} 13.0\n'
            + "\n".join(
                f"vllm:spec_decode_num_accepted_tokens_per_pos_total"
                f'{{engine="{rank}",position="{i}"}} {v}.0'
                for i, v in enumerate([7, 5, 1])
            )
            for rank in range(4)
        ]
    )
    assert smoke.rates(metrics) == [36, 108, 52, 28, 20, 4]


@pytest.mark.parametrize("modified", [False, True])
def test_snapshot_reference_flags_the_first_disagreement(tmp_path, modified):
    snapshot, recover = tmp_path / "snapshot", tmp_path / "recover"
    for path in [snapshot, recover]:
        path.mkdir()
        meta = dict(
            round=6,
            prompts_sha256="m",
            target_config_sha256="c",
            tokenizer_sha256="t",
            sampling={},
            arm=path.name,
            draft_tokens=10,
            accepted_prefix_hist=[1, 2, 3, 4],
            all_drafts_three_tokens=True,
        )
        (path / "capture.json").write_text(json.dumps(meta))
        for repeat in range(2):
            rows = [dict(idx=1, ids=[37, 21], selected_logp=[-0.9, -0.2], top_logp=[{}, {}])]
            if modified and path == recover and repeat == 1:
                rows[0]["ids"][1] = 42
            (path / f"repeat-{repeat}.json").write_text(json.dumps(rows))
    args = SimpleNamespace(
        plain=None, snapshot=snapshot, recover=recover, output=tmp_path / "report"
    )
    if modified:
        with pytest.raises(SystemExit):
            smoke.compare(args)
    else:
        smoke.compare(args)
    report = json.loads(args.output.read_text())
    assert report["reference"] == "snapshot"
    assert report["greedy_passed"] is not modified
    if modified:
        assert report["arms"]["recover"]["first_divergences"][0]["token_pos"] == 1
