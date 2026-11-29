import importlib.util
import json
import sys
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
                f"vllm:spec_decode_num_{kind}_tokens_per_pos_total"
                f'{{engine="{rank}",position="{i}"}} {v}.0'
                for kind, counts in (("draft", [9, 9, 9]), ("accepted", [7, 5, 1]))
                for i, v in enumerate(counts)
            )
            for rank in range(4)
        ]
    )
    assert smoke.rates(metrics) == [36, 108, 52, 36, 36, 36, 28, 20, 4]


@pytest.mark.parametrize("depth", [1, 2, 3, 5, 7])
def test_fixed_depth_histogram_includes_shortened_events(depth):
    metrics = "\n".join(
        [
            'vllm:spec_decode_num_drafts_total{engine="0"} 3',
            f'vllm:spec_decode_num_draft_tokens_total{{engine="0"}} {2 * depth - 1}',
            f'vllm:spec_decode_num_accepted_tokens_total{{engine="0"}} {depth}',
        ]
        + [
            f'vllm:spec_decode_num_{kind}_tokens_per_pos_total{{position="{i}"}} {value}'
            for i in range(depth)
            for kind, value in (("draft", 1 if i == depth - 1 else 2), ("accepted", 1))
        ]
    )
    report = smoke.draft_statistics("", metrics, depth)
    assert report["draft_steps"] == 3
    assert report["shortened_draft_steps"] == 2
    assert report["accepted_prefix_hist"] == [2, *([0] * (depth - 1)), 1]
    assert report["verified_depth_histogram"][-2:] == ([2, 1] if depth == 1 else [1, 1])
    assert report["all_drafts_configured_depth"] is False
    with pytest.raises(ValueError, match="exceeds configured depth"):
        smoke.rates(metrics, depth - 1)
    impossible = metrics.replace(
        f'accepted_tokens_per_pos_total{{position="{depth - 1}"}} 1',
        f'accepted_tokens_per_pos_total{{position="{depth - 1}"}} 2',
    )
    with pytest.raises(ValueError, match="Inconsistent"):
        smoke.draft_statistics("", impossible, depth)


@pytest.mark.parametrize("rank", [None, 0])
def test_capture_records_route_and_checks_counters(tmp_path, monkeypatch, rank):
    target = tmp_path / "target"
    target.mkdir()
    for name in ("config.json", "tokenizer.json"):
        (target / name).write_text("{}")
    prompts = tmp_path / "prompts"
    prompts.write_text(
        json.dumps(
            dict(
                forbidden_token_ids=list(range(120)),
                prompts=[dict(idx=i, ids=[i]) for i in range(16)],
            )
        )
    )
    tokenizer = SimpleNamespace(
        decode=lambda ids, **kwargs: str(ids[0]),
        encode=lambda word, **kwargs: SimpleNamespace(ids=[int(word)]),
    )
    monkeypatch.setitem(
        sys.modules,
        "tokenizers",
        SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _: tokenizer)),
    )
    monkeypatch.setattr(smoke.os, "umask", lambda _: None)
    monkeypatch.setattr(smoke.time, "sleep", lambda _: None)
    concurrency = 16 if rank is None else 1
    executor = smoke.concurrent.futures.ThreadPoolExecutor

    def pool(*, max_workers):
        assert max_workers == concurrency
        return executor(max_workers=max_workers)

    monkeypatch.setattr(smoke.concurrent.futures, "ThreadPoolExecutor", pool)
    calls = []

    def get(url, body=None, *, headers=None):
        if url.endswith("/metrics"):
            if not calls:
                return b""
            return (
                b'vllm:spec_decode_num_drafts_total{engine="0"} 1\n'
                b'vllm:spec_decode_num_draft_tokens_total{engine="0"} 1\n'
                b'vllm:spec_decode_num_draft_tokens_per_pos_total{position="0",engine="0"} 1\n'
            )
        calls.append(body["prompt"])
        assert headers == ({} if rank is None else {"X-data-parallel-rank": "0"})
        return json.dumps(
            dict(
                choices=[
                    dict(
                        token_ids=[120],
                        finish_reason="length",
                        logprobs=dict(top_logprobs=[{}], token_logprobs=[-1]),
                    )
                ],
                usage=dict(completion_tokens=1, prompt_tokens=1),
            )
        ).encode()

    monkeypatch.setattr(smoke, "get", get)
    output = tmp_path / "capture"
    smoke.capture(
        SimpleNamespace(
            target=target,
            prompts=prompts,
            output=output,
            round=0,
            model="chonk",
            base_url="http://localhost",
            depth=1,
            arm="snapshot",
            serial_rank=rank,
        )
    )
    assert len(calls) == 32
    if rank is not None:
        assert calls == [[i] for i in range(16)] * 2
    capture = json.loads((output / "capture.json").read_text())
    assert capture["concurrency"] == concurrency
    assert capture["data_parallel_rank"] == rank
    assert capture["verified_depth_histogram"] == [0, 1]


@pytest.mark.parametrize("modified", [None, "token", "concurrency", "data_parallel_rank"])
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
        if modified in ("concurrency", "data_parallel_rank"):
            meta[modified] = int(path == recover)
        (path / "capture.json").write_text(json.dumps(meta))
        for repeat in range(2):
            rows = [dict(idx=1, ids=[37, 21], selected_logp=[-0.9, -0.2], top_logp=[{}, {}])]
            if modified == "token" and path == recover and repeat == 1:
                rows[0]["ids"][1] = 42
            (path / f"repeat-{repeat}.json").write_text(json.dumps(rows))
    args = SimpleNamespace(
        plain=None, snapshot=snapshot, recover=recover, output=tmp_path / "report"
    )
    if modified in ("concurrency", "data_parallel_rank"):
        with pytest.raises(ValueError, match=f"Unmatched capture field {modified}"):
            smoke.compare(args)
        return
    if modified == "token":
        with pytest.raises(SystemExit):
            smoke.compare(args)
    else:
        smoke.compare(args)
    report = json.loads(args.output.read_text())
    assert report["reference"] == "snapshot"
    assert report["greedy_passed"] is (modified is None)
    if modified == "token":
        assert report["arms"]["recover"]["first_divergences"][0]["token_pos"] == 1
