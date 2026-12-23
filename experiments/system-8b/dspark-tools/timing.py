"""Closed-loop streaming measurements and separate greedy token controls."""

import asyncio
import hashlib
import json
import math
import time

from runtime import paired
from smoke import OFF

from apertus_bench.client import StreamingChatClient
from apertus_bench.dspark_paired import write_json, write_jsonl
from apertus_bench.dspark_paired_timing import CounterCheck, drain, load_summary, monitor_loop_lag
from apertus_bench.load import MetricsSampler
from apertus_bench.prometheus import parse_speculative_snapshot, speculative_delta
from apertus_bench.stats import distribution
from apertus_bench.workloads import Prompt

CAP = 512


async def pool_map(keys, load, call):
    iterator = iter(enumerate(keys))
    results = [None] * len(keys)

    async def work():
        for index, key in iterator:
            results[index] = await call(index, key)

    await asyncio.gather(*(work() for _ in range(load)))
    return results


async def capture(client, out, deployment, tasks, order, load, tok):
    """Use native token IDs so parser-generated call IDs cannot cause divergence."""

    async def one(index, key):
        task = tasks[key]
        body = dict(
            model=paired.MODEL,
            messages=task["messages"],
            tools=task["tools"],
            temperature=0,
            top_p=1,
            seed=1,
            return_token_ids=True,
            max_tokens=CAP,
            chat_template_kwargs=OFF,
        )
        response = await client.http.post(client.base_url + "/v1/chat/completions", json=body)
        raw = response.json()
        choice = (raw.get("choices") or [{}])[0]
        tokens = choice.get("token_ids") or []
        text = tok.decode(tokens, skip_special_tokens=False)
        count = (raw.get("usage") or {}).get("completion_tokens")
        ok = response.is_success and bool(tokens) and len(tokens) == count
        return dict(
            prompt_id=key,
            workload=task["category"],
            response=raw,
            measurement=dict(
                success=ok,
                completion_tokens=count,
                output=text,
                output_sha256=hashlib.sha256(text.encode()).hexdigest(),
            ),
        )

    repeats = []
    for i in (1, 2):
        cases = await pool_map(order[:32], load, one)
        record = dict(
            model=paired.MODEL,
            deployment_id=deployment,
            sampling=dict(temperature=0, top_p=1, seed=1, load=load),
            base_url=client.base_url,
            cases=cases,
        )
        write_json(out / f"capture-{i}-raw.json", record)
        repeats.append(record)
    return repeats


def counters_ok(spec, k):
    n = spec.get("drafts", 0)
    d = spec.get("draft_tokens", 0)
    a = spec.get("accepted_tokens", 0)
    if not k:
        return n == d == a == 0
    rates = list(spec.get("acceptance_rate_per_position", {}).values())
    return (
        0 < n <= d <= n * k
        and 0 < a <= d
        and len(rates) == k
        and all(r is not None and 0 <= r <= 1 for r in rates)
        and rates == sorted(rates, reverse=True)
        and math.isclose(sum(rates) * n, a)
    )


def parser_exceptions(log, offset):
    with log.open("rb") as stream:
        stream.seek(offset)
        data = stream.read()
    return dict(
        nonstream=data.count(b"Error extracting tool calls from Apertus response"),
        stream=data.count(b"Error in Apertus streaming tool call extraction"),
    )


def error_code(message):
    if not message:
        return None
    if message.startswith("stream completed without usage"):
        return "MissingUsage"
    label = message.partition(":")[0]
    return label if label.isidentifier() else "RequestError"


async def measure(client, out, k, load, run):
    """Bracket only the measured work with drained metric snapshots."""
    check = CounterCheck(client.model)

    async def fetch():
        raw = (await client.http.get(client.base_url + "/metrics")).raise_for_status().text
        check.observe(raw)
        return raw

    before = await drain(fetch, client.model)
    (out / "metrics_before.prom").write_text(before)
    sampler = MetricsSampler(fetch, 1, model=client.model)
    stop = asyncio.Event()
    lags = []
    watchdog = asyncio.create_task(monitor_loop_lag(stop, lags))
    sampler.start()
    log = out.parent / "server.log"
    offset = log.stat().st_size
    cpu = time.thread_time()
    start = time.monotonic()
    try:
        results = await run()
        seconds = time.monotonic() - start
        cpu_seconds = time.thread_time() - cpu
    finally:
        stop.set()
        await watchdog
        await sampler.stop()
    after = await drain(fetch, client.model)
    (out / "metrics_after.prom").write_text(after)
    write_jsonl(out / "metrics_timeseries.jsonl", sampler.samples)
    spec = speculative_delta(
        *(parse_speculative_snapshot(s, client.model) for s in (before, after))
    )
    signals = load_summary(sampler, before, after, client.model)
    metrics = dict(
        seconds=seconds,
        concurrency=load,
        client_thread_cpu_seconds=cpu_seconds,
        parser_exceptions=parser_exceptions(log, offset),
        loop_lag_ms=distribution(lags),
        counters=spec,
        load=signals,
        counter_resets=sorted(check.resets),
        counters_ok=not check.resets and counters_ok(spec, k),
    )
    write_json(out / "metrics.json", metrics)
    return results, metrics


async def timing(client, out, k, load, tasks, order):
    async def request(index, key):
        t = tasks[key]
        prompt = Prompt(key, t["category"], t["messages"], CAP, OFF)
        return await client.request(
            prompt,
            index,
            tools=t["tools"],
            temperature=0,
            top_p=1,
            seed=1,
            max_tokens=CAP,
            ignore_eos=False,
            store_output=True,
        )

    warm = await pool_map(order[: max(load, 4)], load, request)
    write_jsonl(out / "warmup-raw.jsonl", [r.to_dict() for r in warm])
    measured, metrics = await measure(client, out, k, load, lambda: pool_map(order, load, request))
    write_jsonl(out / "decoded-raw.jsonl", [r.to_dict() for r in measured])
    responses = {}
    rows = []
    for r in measured:
        calls = [c["function"] for c in r.tool_calls or []]
        responses[r.prompt_id] = [{c["name"]: c["arguments"]} for c in calls]
        rows.append(
            dict(
                id=r.prompt_id,
                category=r.workload,
                success=r.success,
                status=r.status_code,
                error=error_code(r.error),
                finish=r.finish_reason,
                prompt_tokens=r.prompt_tokens,
                completion_tokens=r.completion_tokens,
                ttft_ms=r.ttft_ms,
                tpot_ms=r.tpot_ms,
                e2e_ms=r.e2e_ms,
                calls=len(calls),
                unparsed_marker=not calls and "<|tools_prefix|>" in (r.final_output or ""),
                reasoning=bool(r.reasoning_output),
                output_sha256=hashlib.sha256(
                    json.dumps([r.final_output, calls], sort_keys=True).encode()
                ).hexdigest(),
            )
        )
    write_json(out / "responses-raw.json", responses)
    write_jsonl(out / "requests.jsonl", rows)
    return rows, metrics, all(r.success for r in warm)


def summary(rows, scores, metrics, warm):
    for r in rows:
        r.update(scores[r["id"]])
        valid = (
            r["success"]
            and r["correct"]
            and not r["malformed"]
            and r["finish"] in ("stop", "tool_calls")
            and r["calls"] == r["required"]
        )
        r["credited"] = r["required"] if valid else 0
    success = [r for r in rows if r["success"]]
    counted = all(r["completion_tokens"] and r["prompt_tokens"] for r in rows if r["status"] == 200)
    seconds = metrics["seconds"]
    credit = sum(r["credited"] for r in rows)
    tokens = sum(r["completion_tokens"] or 0 for r in rows)
    return dict(
        **metrics,
        n=len(rows),
        transport=len(success) / len(rows),
        complete_usage=counted,
        reliable=(len(success) >= 0.99 * len(rows) and counted and warm and metrics["counters_ok"]),
        warm=warm,
        correct_calls=credit,
        correct_calls_s=credit / seconds,
        correct_tasks=sum(bool(r["credited"]) for r in rows),
        requests_s=len(rows) / seconds,
        tokens_s=tokens / seconds,
        output_tokens=tokens,
        correct_ms=distribution(r["e2e_ms"] for r in rows if r["credited"]),
        **{
            m: distribution(r[m] for r in success if r[m] is not None)
            for m in ("ttft_ms", "e2e_ms", "tpot_ms", "prompt_tokens", "completion_tokens")
        },
    )


def connect(url):
    return StreamingChatClient(url, paired.MODEL, None, timeout_seconds=600)
