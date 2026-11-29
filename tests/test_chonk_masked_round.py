import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

path = Path(__file__).resolve().parents[1] / "experiments/chonk-rollout/masked_round.py"
spec = importlib.util.spec_from_file_location("masked_round", path)
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)


def response(ids, prompt, *, count=None, done=True):
    choice = {"token_ids": ids, "prompt_token_ids": prompt, "finish_reason": "stop"}
    usage = {
        "prompt_tokens": len(prompt),
        "completion_tokens": len(ids) if count is None else count,
    }
    events = [{"choices": [choice]}, {"choices": [], "usage": usage, "metrics": {"queue_ms": 3}}]
    data = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
    if done:
        data += "data: [DONE]\n\n"
    return httpx.Response(200, text=data)


class TestTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return str(ids[0])

    def encode(self, word, add_special_tokens=False):
        return SimpleNamespace(ids=[int(word)])


async def test_masks_and_seeded_prompt_order_match_across_cells(tmp_path):
    prompts = [{"idx": i, "ids": [7, i], "n": 2} for i in range(128)]
    forbidden, words, group = mr.inputs(
        {"forbidden_token_ids": list(range(120)), "prompts": prompts}, TestTokenizer(), 6
    )
    calls = []

    def endpoint(request):
        if request.url.path == "/metrics":
            return httpx.Response(200, text="vllm:generation_tokens_total 1\n")
        body = json.loads(request.content)
        calls.append(body)
        token = 1000 if "1000" not in body.get("bad_words", []) else 1001
        return response([token], body["prompt"])

    async with httpx.AsyncClient(
        base_url="http://test", transport=httpx.MockTransport(endpoint)
    ) as client:
        for mode in ("on", "off"):
            out = tmp_path / mode
            out.mkdir()
            args = SimpleNamespace(model="chonk", mask=mode, round=6, output=out)
            await mr.probe(client, args, group[0], TestTokenizer(), forbidden, words)
            await mr.measure(client, args, group, forbidden, words)
            summary = json.loads((out / "summary.json").read_text())
            assert summary["passed"] and summary["server_timed_requests"] == 256
            assert len((out / "requests.jsonl").read_text().splitlines()) == 256
    masked, plain = calls[3:259], calls[262:]
    assert len({b["seed"] for b in masked}) == len(masked) == len(plain) == 256
    assert group[0]["idx"] == 96 and group[-1]["idx"] == 111
    for a, b in zip(masked, plain, strict=True):
        assert a.pop("bad_words") == words
        assert a == b


@pytest.mark.parametrize("mode", ["forbidden", "missing_ids", "incomplete", "rejected"])
async def test_invalid_controls_fail_closed(tmp_path, mode):
    def endpoint(request):
        body = json.loads(request.content)
        if mode == "rejected":
            return httpx.Response(400)
        return response(
            [101 if mode == "forbidden" else 1000],
            body["prompt"],
            count=2 if mode == "missing_ids" else 1,
            done=mode != "incomplete",
        )

    async with httpx.AsyncClient(
        base_url="http://test", transport=httpx.MockTransport(endpoint)
    ) as client:
        with pytest.raises(ValueError):
            await mr.probe(
                client,
                SimpleNamespace(model="chonk", output=tmp_path),
                {"idx": 96, "ids": [1], "n": 1},
                TestTokenizer(),
                set(range(120)),
                [str(i) for i in range(120)],
            )
