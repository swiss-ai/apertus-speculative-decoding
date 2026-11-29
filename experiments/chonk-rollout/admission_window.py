"""Measure initial admission on four Chonk engines with 64 masked requests per engine."""

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
from masked_round import N, inputs, probe, request, save, sha256
from scheduler_samples import engine_counts, sample
from tokenizers import Tokenizer

WINDOW_S = 35
RANKS = 4
INITIAL_WINDOW_S = 10


def full_offer_scrapes(path, start, first_completion):
    count = 0
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if "end" not in record or not start <= record["end"] < first_completion:
            continue
        if record["end"] - start > INITIAL_WINDOW_S:
            continue
        running = engine_counts(record, "running")
        waiting = engine_counts(record, "waiting")
        offered = {r: running[r] + waiting[r] for r in running.keys() & waiting.keys()}
        if any(n > 64 for n in offered.values()):
            raise ValueError("An engine exceeded 64 offered requests")
        count += offered == dict.fromkeys(range(RANKS), 64)
    return count


async def main(args):
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer_file = args.target / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    manifest = json.loads(args.prompts.read_text())
    forbidden, words, prompts = inputs(manifest, tokenizer, args.round)
    if args.provenance:
        save(
            args.output / "metadata.json",
            dict(
                argv=sys.argv,
                round=args.round,
                routing="X-data-parallel-rank",
                offers_per_rank=64,
                window_s=WINDOW_S,
                manifest_sha256=sha256(args.prompts),
                tokenizer_sha256=sha256(tokenizer_file),
                provenance=json.loads(args.provenance.read_text()),
            ),
        )
    limits = httpx.Limits(max_connections=270, max_keepalive_connections=270)
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8000", trust_env=False, limits=limits, timeout=120
    ) as client:
        await probe(client, args, prompts[0], tokenizer, forbidden, words)
        before = await client.get("/metrics")
        before.raise_for_status()
        (args.output / "before.prom").write_text(before.text)
        records = []
        tasks = []

        async def offer(body, row):
            row["sent"] = time.perf_counter()
            try:
                async with client.stream(
                    "POST",
                    "/v1/completions",
                    json=body,
                    headers={"X-data-parallel-rank": str(row["rank"])},
                ) as response:
                    row["http_status"] = response.status_code
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        event = line[5:].strip()
                        if event == "[DONE]":
                            row["completed"] = time.perf_counter()
                            return
                        event = json.loads(event)
                        if "error" in event:
                            raise ValueError(str(event["error"])[:250])
                        for choice in event.get("choices", []):
                            ids = choice.get("token_ids") or []
                            if ids and "first" not in row:
                                row["first"] = time.perf_counter()
                            row["tokens_seen"] += len(ids)
                            row["forbidden_seen"] += sum(t in forbidden for t in ids)
                    raise ValueError("stream ended without terminal marker")
            except (httpx.HTTPError, ValueError) as error:
                row["error"] = str(error)[:250]

        start = time.perf_counter()
        for prompt in prompts:
            for idx in range(N):
                row = dict(
                    prompt_idx=prompt["idx"],
                    sample=idx,
                    rank=idx % RANKS,
                    tokens_seen=0,
                    forbidden_seen=0,
                )
                records.append(row)
                tasks.append(
                    asyncio.create_task(offer(request(args.model, prompt, idx, words), row))
                )
        with (args.output / "gauges.jsonl").open("x", buffering=1) as f:
            while time.perf_counter() - start < WINDOW_S:
                try:
                    rec = await asyncio.to_thread(sample)
                except OSError as error:
                    rec = dict(time=time.perf_counter(), error=str(error))
                f.write(json.dumps(rec, allow_nan=False) + "\n")
                await asyncio.sleep(0.5)
        end = time.perf_counter()
        for task in tasks:
            task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                raise result
        save(args.output / "offered.json", records)
        after = await client.get("/metrics")
        after.raise_for_status()
        (args.output / "after.prom").write_text(after.text)
    meta = dict(
        start=start,
        end=end,
        window_s=WINDOW_S,
        round=args.round,
        rank_rule="sample % 4",
        offered_per_rank=dict(Counter(row["rank"] for row in records)),
        manifest_sha256=sha256(args.prompts),
        tokenizer_sha256=sha256(tokenizer_file),
        http_200=sum(r.get("http_status") == 200 for r in records),
        errors=sum("error" in r for r in records),
        forbidden_tokens_seen=sum(r["forbidden_seen"] for r in records),
        finished_before_close=sum("completed" in r for r in records),
    )
    save(args.output / "summary.json", meta)
    if meta["http_200"] != 256 or meta["errors"] or meta["forbidden_tokens_seen"]:
        raise RuntimeError("admission probe failed; inspect retained records")
    if args.require_full_offer:
        complete = min((r["completed"] for r in records if "completed" in r), default=end)
        if not full_offer_scrapes(args.output / "gauges.jsonl", start, complete):
            raise RuntimeError("no simultaneous full-offer scrape in the initial admission window")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--round", type=int, default=6)
    parser.add_argument("--model", default="chonk")
    parser.add_argument("--provenance", type=Path, help="verified deployment metadata JSON")
    parser.add_argument("--require-full-offer", action="store_true")
    asyncio.run(main(parser.parse_args()))
