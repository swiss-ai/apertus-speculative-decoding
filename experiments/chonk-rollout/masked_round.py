"""Run one Chonk DAPO prompt group with identical sampling seeds across serving arms."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import httpx

CONTEXT = 16_384
P = N = 16
SEED_BASE = 20261129


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timing_present(metrics):
    if not isinstance(metrics, dict):
        return False
    return all(
        isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
        for value in (metrics.get("queue_time_ms"), metrics.get("generation_time_ms"))
    )


def inputs(manifest, tokenizer, rnd):
    forbidden = manifest["forbidden_token_ids"]
    require(len(set(forbidden)) == len(forbidden) == 120, "expected 120 forbidden token IDs")
    words = [tokenizer.decode([t], skip_special_tokens=False) for t in forbidden]
    require(len(set(words)) == 120 and all(words), "forbidden strings are invalid")
    for word, tid in zip(words, forbidden, strict=True):
        require(tokenizer.encode(word, add_special_tokens=False).ids == [tid], "mask ID mismatch")
    prompts = manifest["prompts"][P * rnd : P * (rnd + 1)]
    require(len(prompts) == P, "incomplete round")
    for prompt in prompts:
        require(prompt["n"] == len(prompt["ids"]) < CONTEXT, "invalid prompt size")
    require(len({p["idx"] for p in prompts}) == P, "duplicate prompt")
    return set(forbidden), words, prompts


def request(model, prompt, sample, mask):
    seed = SEED_BASE + prompt["idx"] * N + sample
    body = dict(
        model=model,
        prompt=prompt["ids"],
        max_tokens=CONTEXT - prompt["n"],
        temperature=1.0,
        top_p=1.0,
        stop_token_ids=[12],
        skip_special_tokens=False,
        seed=seed,
        return_token_ids=True,
        stream=True,
        stream_options={"include_usage": True},
    )
    if mask:
        body["bad_words"] = mask
    return body


async def stream(client, body):
    """Retain emitted IDs even on partial, malformed, or failed responses."""
    t_start = time.perf_counter()
    rec = dict(
        t_start=t_start,
        t_first=None,
        t_first_text=None,
        output_ids=[],
        finish_reason=None,
        engine_metrics=None,
        status=None,
        error=None,
        request_id=None,
        usage=None,
    )
    saw_done = False
    try:
        async with client.stream("POST", "/v1/completions", json=body) as response:
            rec["status"] = response.status_code
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                require(not saw_done, "SSE data after terminal marker")
                if data == "[DONE]":
                    saw_done = True
                    continue
                event = json.loads(data)
                require("error" not in event, "SSE error")
                if event.get("usage"):
                    rec["usage"] = event["usage"]
                if event.get("metrics"):
                    rec["engine_metrics"] = event["metrics"]
                if event.get("id"):
                    rec["request_id"] = event["id"]
                for ch in event.get("choices", []):
                    if ch.get("token_ids"):
                        if rec["t_first"] is None:
                            rec["t_first"] = time.perf_counter()
                        rec["output_ids"].extend(ch["token_ids"])
                    if ch.get("text") and rec["t_first_text"] is None:
                        rec["t_first_text"] = time.perf_counter()
                    if ch.get("prompt_token_ids") is not None:
                        require(ch["prompt_token_ids"] == body["prompt"], "prompt IDs mismatch")
                    if ch.get("finish_reason"):
                        rec["finish_reason"] = ch["finish_reason"]
        require(saw_done, "incomplete SSE stream")
        require(rec["finish_reason"] in ("stop", "length"), "missing or invalid finish reason")
        require(rec["t_first"] is not None, "response omitted emitted token IDs")
        require(
            rec["usage"] and rec["usage"]["prompt_tokens"] == len(body["prompt"]),
            "missing usage or prompt token count mismatch",
        )
        require(
            rec["usage"]["completion_tokens"] == len(rec["output_ids"]),
            "output token IDs do not cover reported completion",
        )
        require(len(rec["output_ids"]) <= body["max_tokens"], "generation exceeded cap")
    except (httpx.HTTPError, ValueError, KeyError, TypeError, UnicodeError) as exc:
        rec["error"] = str(exc)[:500]
    rec["t_end"] = time.perf_counter()
    rec["ttft"] = rec["t_first"] - t_start if rec["t_first"] is not None else None
    rec["latency"] = rec["t_end"] - t_start
    return rec


async def probe(client, args, prompt, tokenizer, forbidden, words):
    body = request(args.model, prompt, 0, words)
    body.update(max_tokens=1, temperature=0)
    greedy = await stream(client, body)
    save(args.output / "probes.json", dict(greedy=greedy, passed=False))
    require(not greedy["error"], f"greedy preflight failed: {greedy['error']}")
    (first,) = greedy["output_ids"]
    word = tokenizer.decode([first], skip_special_tokens=False)
    require(
        tokenizer.encode(word, add_special_tokens=False).ids == [first],
        "greedy positive-control token does not round-trip",
    )
    require(first not in forbidden, "masked greedy emitted forbidden ID")
    banned = await stream(client, {**body, "bad_words": words + [word]})
    sampled = await stream(client, {**body, "temperature": 1.0, "max_tokens": 16})
    passed = (
        not banned["error"]
        and not sampled["error"]
        and first not in banned["output_ids"]
        and forbidden.isdisjoint(banned["output_ids"] + sampled["output_ids"])
    )
    result = dict(greedy=greedy, extra_ban=banned, sampled=sampled, passed=passed)
    save(args.output / "probes.json", result)
    require(passed, "mask positive control or sampled preflight failed; inspect probes.json")


async def measure(client, args, prompts, forbidden, words):
    before = await client.get("/metrics")
    before.raise_for_status()
    (args.output / "before.prom").write_text(before.text)
    mask = words if args.mask == "on" else []
    progress_path = args.output / "requests.partial.jsonl"
    retain_progress = getattr(args, "retain_progress", False)
    strict_timing = getattr(args, "require_server_timing", False)

    async def one(prompt, sample, progress):
        body = request(args.model, prompt, sample, mask)
        rec = await stream(client, body)
        rec.update(
            prompt_idx=prompt["idx"],
            sample=sample,
            round=args.round,
            seed=body["seed"],
            prompt_n=prompt["n"],
            max_tokens=body["max_tokens"],
            forbidden_count=sum(t in forbidden for t in rec["output_ids"]),
            completion_tokens=len(rec["output_ids"]),
        )
        if progress is not None:
            progress.write(json.dumps(rec, separators=(",", ":")) + "\n")
        return rec

    print(f"Round {args.round} starting: 256 requests, mask {args.mask}", flush=True)
    with progress_path.open("x", buffering=1) if retain_progress else nullcontext() as progress:
        start = time.perf_counter()
        # Schedule tasks in the same prompt-major order as the historical rollout client.
        rows = await asyncio.gather(*(one(p, s, progress) for p in prompts for s in range(N)))
    end = max(rec["t_end"] for rec in rows)
    with (args.output / "requests.jsonl").open("x") as f:
        for rec in rows:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    flush_s = getattr(args, "metrics_flush_s", 0)
    if flush_s:
        await asyncio.sleep(flush_s)
    after = await client.get("/metrics")
    after.raise_for_status()
    (args.output / "after.prom").write_text(after.text)
    ok = [r for r in rows if not r["error"]]
    hits = sum(r["forbidden_count"] for r in rows)
    last = max(rows, key=lambda r: r["t_end"])
    count = sum(r["completion_tokens"] for r in ok)
    server_timed = sum(
        timing_present(r["engine_metrics"]) if strict_timing else r["engine_metrics"] is not None
        for r in ok
    )
    report = dict(
        round=args.round,
        mask=args.mask,
        n_requests=len(rows),
        n_ok=len(ok),
        n_errors=len(rows) - len(ok),
        wall_s=end - start,
        t_start=start,
        t_end=end,
        forbidden_token_count=hits,
        total_tokens=count,
        tokens_per_s=count / (end - start),
        server_timed_requests=server_timed,
        last={
            k: last[k]
            for k in (
                "prompt_idx",
                "sample",
                "ttft",
                "latency",
                "completion_tokens",
                "finish_reason",
                "error",
            )
        },
        passed=(
            len(ok) == P * N
            and (args.mask == "off" or hits == 0)
            and (not strict_timing or server_timed == P * N)
        ),
    )
    save(args.output / "summary.json", report)
    print(json.dumps(report), flush=True)
    require(report["passed"], "full round failed; inspect requests.jsonl")
    if retain_progress:
        progress_path.unlink()


async def main(args):
    from tokenizers import Tokenizer

    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    tok_path = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    tokenizer = Tokenizer.from_file(str(tok_path))
    manifest = json.loads(args.prompts.read_text())
    forbidden, words, prompts = inputs(manifest, tokenizer, args.round)
    save(
        args.output / "metadata.json",
        dict(
            argv=sys.argv,
            model=args.model,
            client_sha256=sha256(Path(__file__)),
            prompts_sha256=sha256(args.prompts),
            tokenizer_sha256=sha256(tok_path),
            forbidden_ids=sorted(forbidden),
            seed_base=SEED_BASE,
            round=args.round,
            prompts=[p["idx"] for p in prompts],
            samples=N,
            mask=args.mask,
            context=CONTEXT,
            temperature=1.0,
            top_p=1.0,
            stop_token_ids=[12],
            base_url=args.base_url,
            sample_seed_rule="seed_base + prompt_idx * 16 + sample",
            ttft_definition="first emitted token ID on client monotonic clock; includes prefill",
            job_id=os.environ.get("SLURM_JOB_ID"),
            routing="natural data parallel",
            **({"provenance": json.loads(args.provenance.read_text())} if args.provenance else {}),
        ),
    )
    limits = httpx.Limits(max_connections=P * N + 8, max_keepalive_connections=P * N + 8)
    async with httpx.AsyncClient(
        base_url=args.base_url, limits=limits, timeout=1200, trust_env=False
    ) as client:
        print("Checking 120-token mask on greedy and sampled requests", flush=True)
        await probe(client, args, prompts[0], tokenizer, forbidden, words)
        await measure(client, args, prompts, forbidden, words)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="HTTP origin of the served vLLM model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--round", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True, help="new directory for one cell")
    parser.add_argument("--mask", choices=["on", "off"], required=True)
    parser.add_argument("--provenance", type=Path, help="verified deployment metadata JSON")
    parser.add_argument("--require-server-timing", action="store_true")
    parser.add_argument("--metrics-flush-s", type=float, default=0)
    parser.add_argument("--retain-progress", action="store_true", help="persist completed streams")
    asyncio.run(main(parser.parse_args()))
