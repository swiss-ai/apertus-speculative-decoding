"""Time barrier-released rollout groups via the loopback SGLang native API."""

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer


async def request(client, url, i, prompts, temperature, repeat, seed_base, start):
    params = dict(
        temperature=temperature,
        top_p=1,
        max_new_tokens=(32, 64, 96, 128)[i % 4],
        ignore_eos=True,
        sampling_seed=seed_base + i,
    )
    payload = dict(input_ids=prompts[(i + repeat) % len(prompts)], sampling_params=params)
    async with client.post(url + "/generate", json=payload) as response:
        if response.status != 200:
            raise ValueError((response.status, (await response.text())[:400]))
        result = await response.json()
    elapsed = time.monotonic() - start
    meta = result["meta_info"]
    ids = result["output_ids"]
    if len(ids) != params["max_new_tokens"]:
        raise ValueError("wrong fixed output length")
    return dict(i=i, finish_s=elapsed, output_ids=ids, meta_info=meta)


async def measure(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    messages = json.loads(args.prompts.read_text())
    prompts = [
        tokenizer.apply_chat_template(
            m, tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False
        )
        for m in messages
    ]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as client:
        for temperature, size in [(0, 1), (0, 8), (1, 8), (1, 64)]:
            for repeat in range(3):
                cell = args.out / f"t{temperature}-n{size}-r{repeat}"
                cell.mkdir()
                config = dict(
                    temperature=temperature,
                    offered=size,
                    group=repeat,
                    top_p=1.0,
                    seed_base=107 + 64 * repeat,
                    prompt_sha256=hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
                    output_caps=[32, 64, 96, 128],
                    prompt_token_counts=list(map(len, prompts)),
                    arm=args.out.name,
                )
                (cell / "metadata.json").write_text(json.dumps(config, indent=2) + "\n")
                async with client.get(args.url + "/metrics") as resp:
                    resp.raise_for_status()
                    (cell / "metrics_before.prom").write_text(await resp.text())
                dispatch_unix_s = time.time()
                start = time.monotonic()

                rows = await asyncio.gather(
                    *(
                        request(
                            client,
                            args.url,
                            i,
                            prompts,
                            temperature,
                            repeat,
                            config["seed_base"],
                            start,
                        )
                        for i in range(size)
                    )
                )
                with (cell / "requests.jsonl").open("x") as f:
                    for row in rows:
                        f.write(json.dumps(row) + "\n")
                summary = dict(
                    dispatch_unix_s=dispatch_unix_s,
                    group_seconds=max(r["finish_s"] for r in rows),
                    successful=len(rows),
                    output_tokens=sum(len(r["output_ids"]) for r in rows),
                )
                (cell / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                async with client.get(args.url + "/metrics") as resp:
                    resp.raise_for_status()
                    (cell / "metrics_after.prom").write_text(await resp.text())
                print(cell.name, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("model")
    p.add_argument("prompts", type=Path)
    p.add_argument("out", type=Path)
    asyncio.run(measure(p.parse_args()))
