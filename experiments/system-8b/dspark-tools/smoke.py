"""Exercise both chat transports and replay without external tool execution."""

import asyncio
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from runtime import TEMPLATE, paired, serve, verify

from apertus_bench.client import StreamingChatClient, replay_tools
from apertus_bench.prometheus import parse_speculative_snapshot
from apertus_bench.workloads import Prompt

OFF = {"enable_thinking": False}
QUESTION = "Call get_temperature for Bern now, then report the result."
NAME = "get_temperature"
CITY = {"city": {"type": "string", "description": "City name"}}


def tool(properties, required, description=True):
    params = {"type": "object", "properties": properties, "required": required}
    function = {"name": NAME, "parameters": params}
    if description:
        function["description"] = "Get current temperature in degrees Celsius."
    return [{"type": "function", "function": function}]


def probes():
    basic = tool(CITY, ["city"])
    empty = tool({}, [])
    default = {"type": "integer", "enum": [1, 2], "default": 1}
    history = [{"role": "user", "content": QUESTION}]
    previous = {"type": "function", "id": "t1", "function": {"name": NAME, "arguments": "{}"}}
    follow = [
        *history,
        {"role": "assistant", "tool_calls": [previous], "content": ""},
        {"role": "tool", "tool_call_id": "t1", "content": "17"},
    ]
    return {
        "auto": (history, basic, "auto"),
        "empty": (history, empty, "auto"),
        "missing-description": (history, tool(CITY, ["city"], False), "auto"),
        "default": (history, tool({**CITY, "days": default}, ["city"]), "auto"),
        "continuation": (follow, empty, "auto"),
        "required": (history, basic, "required"),
        "named": (history, basic, {"type": "function", "function": {"name": NAME}}),
    }


def classify(calls):
    try:
        return bool(calls) and all(
            c["id"]
            and c["function"]["name"] == NAME
            and isinstance(json.loads(c["function"]["arguments"]), dict)
            for c in calls
        )
    except (ValueError, KeyError, TypeError):
        return False


async def check(url, out, k, tok, template):
    results = {}
    async with StreamingChatClient(url, paired.MODEL, None, timeout_seconds=180) as client:
        for name, (messages, tools, choice) in probes().items():
            prompt = Prompt(name, "tools", messages, 192, OFF)
            body = dict(
                model=paired.MODEL,
                messages=messages,
                tools=tools,
                tool_choice=choice,
                chat_template_kwargs=OFF,
                temperature=0,
                seed=1,
                max_tokens=192,
                return_token_ids=True,
            )
            response = await client.http.post(url + "/v1/chat/completions", json=body)
            raw = response.json()
            paired.write_json(out / f"{name}-raw.json", raw)
            message = (raw.get("choices") or [{}])[0].get("message") or {}
            if name == "auto":
                response.raise_for_status()
                expected = tok.apply_chat_template(
                    messages,
                    tools=tools,
                    chat_template=template,
                    add_generation_prompt=True,
                    tokenize=False,
                    **OFF,
                )
                match = raw["prompt_token_ids"] == tok.encode(expected, add_special_tokens=False)
            reply = await client.request(
                prompt,
                0,
                temperature=0,
                top_p=1,
                seed=1,
                max_tokens=None,
                ignore_eos=False,
                store_output=True,
                store_stream=True,
                tools=tools,
                tool_choice=choice,
            )
            paired.write_json(out / f"{name}-stream-raw.json", reply.to_dict())
            row = results[name] = dict(
                http=response.status_code,
                valid_call=classify(message.get("tool_calls")),
                stream_http=reply.status_code,
                stream_success=reply.success,
                stream_valid_call=classify(reply.tool_calls),
                finish=reply.finish_reason,
                reasoning=bool(message.get("reasoning") or reply.reasoning_output),
                answered=bool(message.get("content")),
                stream_answered=bool(reply.final_output),
            )
            if name == "auto" and row["stream_valid_call"]:
                history = replay_tools(messages, reply, {c["id"]: "17" for c in reply.tool_calls})
                second = await client.request(
                    Prompt("replay", "tools", history, 192, OFF),
                    1,
                    tools=tools,
                    temperature=0,
                    top_p=1,
                    seed=1,
                    max_tokens=None,
                    ignore_eos=False,
                    store_output=True,
                )
                paired.write_json(out / "replay-raw.json", second.to_dict())
                row["replayed"] = second.success and bool(second.final_output)
    snapshot = httpx.get(url + "/metrics", timeout=30).raise_for_status().text
    (out / "metrics_after.prom").write_text(snapshot)
    counters = parse_speculative_snapshot(snapshot)
    active = counters.drafts > 0 and counters.accepted_tokens > 0
    auto = results["auto"]
    ok = (
        match
        and not auto["reasoning"]
        and auto["valid_call"]
        and auto.get("replayed", False)
        and (active if k else counters.drafts == 0)
    )
    paired.write_json(
        out / "checks.json",
        dict(passed=ok, prompt_match=match, probes=results, counters=counters.to_dict()),
    )
    return ok


def smoke(root, out, variant):
    verify(root, out, variant)
    tok = paired.tokenizer()
    template = (root / "sources" / TEMPLATE).read_text()
    arms = paired.ARMS if variant == "current" else [("plain", 0)]

    def lane(index):
        gpu = paired.gpu_for_block(index + 1)
        passed = []
        for arm, k in arms[index::4]:
            dest = out / f"{arm}-k{k}"
            print(variant, dest.name, gpu["uuid"], flush=True)
            with serve(root, dest, gpu, arm, k) as (url, _):
                passed.append(asyncio.run(check(url, dest, k, tok, template)))
        return all(passed)

    with ThreadPoolExecutor(max_workers=4) as pool:
        passed = all(list(pool.map(lane, range(min(len(arms), 4)))))
    paired.write_json(out / "smoke.json", {"passed": passed, "arms": arms})
    if not passed:
        raise RuntimeError("inspect checks.json")


if __name__ == "__main__":
    smoke(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
