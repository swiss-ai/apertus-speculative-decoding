"""Compare fixed-length decode at matched offered and observed Chonk batch sizes."""

import argparse
import asyncio
import json
import os
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from statistics import median

import httpx
from masked_round import inputs, probe, request, save, sha256, stream, timing_present
from scheduler_samples import engine_counts, sample
from tokenizers import Tokenizer

RANKS = 4
OUTPUT_TOKENS = 256
LOADS = (1, 4, 16, 32)


async def measure(clients, args, prompt, words, forbidden, per_rank, repeat, profile=False):
    path = args.output / f"{'profile' if profile else 'timing'}-r{repeat}-n{per_rank}"
    path.mkdir()
    if args.provenance:
        metadata = json.loads((args.output / "metadata.json").read_text())
        save(path / "metadata.json", dict(**metadata, repeat=repeat, per_rank=per_rank))
    ctl = clients[0]

    async def metrics(name):
        response = await ctl.get("/metrics")
        response.raise_for_status()
        (path / name).write_text(response.text)

    await metrics("before.prom")
    if profile:
        (await ctl.post("/start_profile")).raise_for_status()

    async def one(rank, i):
        sample_id = i * RANKS + rank
        body = request(args.model, prompt, sample_id, words)
        body.update(
            max_tokens=OUTPUT_TOKENS, min_tokens=OUTPUT_TOKENS, ignore_eos=True, stop_token_ids=[]
        )
        row = await stream(clients[rank], body)
        row.update(rank=rank, seed=body["seed"], slot=i, prompt_idx=prompt["idx"])
        return row

    async def poll():
        with (path / "gauges.jsonl").open("x", buffering=1) as f:
            while True:
                try:
                    rec = await asyncio.to_thread(sample)
                except OSError as e:
                    rec = {"error": str(e), "time": time.perf_counter()}
                f.write(json.dumps(rec, allow_nan=False) + "\n")
                await asyncio.sleep(0.25)

    watcher = asyncio.create_task(poll())
    try:
        rows = await asyncio.gather(*(one(r, i) for i in range(per_rank) for r in range(RANKS)))
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        if profile:
            (await ctl.post("/stop_profile")).raise_for_status()
            # The profiler uses the same destination for both loads, including a summary
            # with a stable filename. Move the closed traces before starting the next load.
            files = list(args.profile_dir.glob("*"))
            if not any("trace.json" in item.name for item in files):
                raise RuntimeError("Worker profiler returned no trace files")
            target = path / "profiles"
            target.mkdir()
            for item in files:
                item.rename(target / item.name)
    with (path / "requests.jsonl").open("x") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    await asyncio.sleep(12)
    await metrics("after.prom")
    wall = max(r["t_end"] for r in rows) - min(r["t_start"] for r in rows)
    errors = sum(bool(r["error"]) for r in rows)
    masked = sum(t in forbidden for r in rows for t in r["output_ids"])
    timed = all(timing_present(r["engine_metrics"]) for r in rows)
    gauges = [json.loads(line) for line in (path / "gauges.jsonl").read_text().splitlines()]
    running = [engine_counts(s, "running") for s in gauges]
    peaks = [max((s[r] for s in running if r in s), default=None) for r in range(RANKS)]
    all_active = dict.fromkeys(range(RANKS), per_rank) in running
    passed = (
        not errors
        and not masked
        and all(len(r["output_ids"]) == OUTPUT_TOKENS for r in rows)
        and (not args.require_full_load or (timed and all_active and peaks == [per_rank] * RANKS))
    )
    report = dict(
        per_rank=per_rank,
        repeat=repeat,
        profile=profile,
        prompt_tokens=len(prompt["ids"]),
        completion_tokens_per_request=OUTPUT_TOKENS,
        wall_s=wall,
        generated_tokens=sum(len(r["output_ids"]) for r in rows),
        median_generation_s=median(r["engine_metrics"]["generation_time_ms"] / 1000 for r in rows)
        if passed
        else None,
        observed_running_max_per_rank=peaks,
        observed_full_load_simultaneously=all_active,
        request_errors=errors,
        forbidden_tokens=masked,
        passed=passed,
    )
    save(path / "summary.json", report)
    if not passed:
        raise ValueError(f"Fixed-length cell failed: {path.name}")


async def main(args):
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    tok_file = args.target / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_file))
    forbidden, words, prompts = inputs(json.loads(args.prompts.read_text()), tok, 6)
    prompt = prompts[0]
    save(
        args.output / "metadata.json",
        dict(
            argv=sys.argv,
            prompt_idx=prompt["idx"],
            prompt_tokens=len(prompt["ids"]),
            manifest_sha256=sha256(args.prompts),
            tokenizer_sha256=sha256(tok_file),
            output_tokens=OUTPUT_TOKENS,
            loads=args.loads,
            selected_round=6,
            prompt_policy="one complete rendered prompt replicated, prefix caching off",
            rank_header="X-data-parallel-rank",
            temperature=1,
            top_p=1,
            ignore_eos=True,
            seed_rule="20261129 + 16*prompt_idx + 4*slot + rank",
            timing_repeats=2,
            **({"provenance": json.loads(args.provenance.read_text())} if args.provenance else {}),
        ),
    )
    async with AsyncExitStack() as stack:
        clients = [
            await stack.enter_async_context(
                httpx.AsyncClient(
                    base_url="http://127.0.0.1:8000",
                    headers={"X-data-parallel-rank": str(r)},
                    trust_env=False,
                    timeout=180,
                    limits=httpx.Limits(max_connections=40, max_keepalive_connections=40),
                )
            )
            for r in range(RANKS)
        ]
        await probe(clients[0], args, prompt, tok, forbidden, words)
        for repeat, loads in enumerate((args.loads, tuple(reversed(args.loads)))):
            for n in loads:
                print("timing", repeat, n, flush=True)
                await measure(clients, args, prompt, words, forbidden, n, repeat)
        # Collect CUPTI kernel records in separate post-timing cells.
        if args.profile_dir:
            for n in (1, 32):
                print("profile", n, flush=True)
                await measure(clients, args, prompt, words, forbidden, n, 0, profile=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "prompts", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--loads", type=int, nargs="+", choices=LOADS, default=LOADS)
    parser.add_argument("--provenance", type=Path, help="verified deployment metadata JSON")
    parser.add_argument("--require-full-load", action="store_true")
    parser.add_argument("--model", default="chonk")
    asyncio.run(main(parser.parse_args()))
