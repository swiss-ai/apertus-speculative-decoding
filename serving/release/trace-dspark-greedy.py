"""Compare target-token logprobs at the first 8B DSpark greedy divergence."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

import httpx

from apertus_bench.node_sweep import _stop, _wait_ready
from apertus_bench.workloads import Prompt, load_prompts


async def request(
    client: httpx.AsyncClient, status: dict, prompt: Prompt, *, seed: int, logprobs: bool
) -> dict:
    payload = {
        "model": "swiss-ai/Apertus-v1.5-8B-" + status["arm"],
        "messages": prompt.messages,
        "chat_template_kwargs": prompt.chat_template_kwargs or {},
        "temperature": 0,
        "top_p": 1,
        "seed": seed,
        "max_tokens": 384,
        "return_token_ids": True,
    }
    if logprobs:
        payload.update(logprobs=True, top_logprobs=5, return_tokens_as_token_ids=True)
    response = await client.post(
        f"http://127.0.0.1:{status['port']}/v1/chat/completions", json=payload
    )
    response.raise_for_status()
    return response.json()


def first_token_difference(a: list[int], b: list[int]) -> int | None:
    for index, (left, right) in enumerate(zip(a, b, strict=False)):
        if left != right:
            return index
    return min(len(a), len(b)) if len(a) != len(b) else None


def score_token(choice: dict, position: int, chosen: int, alternative: int) -> dict:
    entries = choice["logprobs"]["content"]
    if position >= len(entries) or entries[position]["token"] != f"token_id:{chosen}":
        return {"available": False}
    entry = entries[position]
    alternatives = sorted(entry["top_logprobs"], key=lambda row: row["logprob"], reverse=True)
    result = {"available": True, "chosen_logprob": entry["logprob"]}
    for rank, candidate in enumerate(alternatives, 1):
        if candidate["token"] == f"token_id:{alternative}":
            result["alternative_rank"] = rank
            result["selected_minus_alternative"] = entry["logprob"] - candidate["logprob"]
            break
    return result


async def measure(reference: Path, output: Path) -> None:
    arms = ("plain", "off-k7")
    source = reference / "a"
    statuses = [json.loads((source / arm / "status.json").read_text()) for arm in arms]
    prompts = load_prompts(reference / "smoke.jsonl")[:6]
    old = [
        json.loads((source / arm / "correctness/capture-1.json").read_text())["cases"][:6]
        for arm in arms
    ]
    with (output / "servers.json").open("x") as out:
        json.dump(statuses, out, indent=2)

    processes = []
    try:
        for status in statuses:
            name = status["arm"]
            arm_path = output / name
            arm_path.mkdir()
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": ",".join(str(gpu) for gpu in status["gpus"]),
                **{k: v.replace("{arm_dir}", str(arm_path)) for k, v in status["env"].items()},
                "VLLM_CACHE_ROOT": str(arm_path / "vllm-cache"),
            }
            with (arm_path / "engine.log").open("xb") as log:
                processes.append(
                    await asyncio.create_subprocess_exec(
                        *status["serve_argv"],
                        "--port",
                        str(status["port"]),
                        env=env,
                        stdout=log,
                        stderr=asyncio.subprocess.STDOUT,
                        start_new_session=True,
                    )
                )
        await asyncio.gather(
            *(
                _wait_ready(
                    status["arm"],
                    status["port"],
                    "swiss-ai/Apertus-v1.5-8B-" + status["arm"],
                    [process],
                    900,
                )
                for status, process in zip(statuses, processes, strict=True)
            )
        )
        rows = []
        async with httpx.AsyncClient(timeout=240) as client:
            for index, prompt in enumerate(prompts):
                per_mode = {}
                for request_logprobs in (False, True):
                    responses = await asyncio.gather(
                        *(
                            request(
                                client, status, prompt, seed=index + 1, logprobs=request_logprobs
                            )
                            for status in statuses
                        )
                    )
                    choices = [response["choices"][0] for response in responses]
                    token_ids = [choice["token_ids"] for choice in choices]
                    prompt_ids = [response["prompt_token_ids"] for response in responses]
                    if not prompt_ids[0] or prompt_ids[0] != prompt_ids[1]:
                        raise ValueError("plain and DSpark used different prompt token IDs")
                    per_mode[request_logprobs] = choices, token_ids
                plain, spec = per_mode[True][1]
                position = first_token_difference(plain, spec)
                comparisons = {
                    "prompt_ordinal": index + 1,
                    "first_difference_token_index": position,
                    "untraced_first_difference": first_token_difference(*per_mode[False][1]),
                    "logprobs_kept_token_sequences": per_mode[False][1] == per_mode[True][1],
                    "matches_reference_output": [
                        hashlib.sha256((choice["message"]["content"] or "").encode()).hexdigest()
                        == capture[index]["measurement"]["output_sha256"]
                        for choice, capture in zip(per_mode[True][0], old, strict=True)
                    ],
                }
                if position is not None and position < min(len(plain), len(spec)):
                    left, right = per_mode[True][0]
                    comparisons["plain"] = score_token(
                        left, position, plain[position], spec[position]
                    )
                    comparisons["dspark"] = score_token(
                        right, position, spec[position], plain[position]
                    )
                rows.append(comparisons)
        with (output / "first-divergence.json").open("x") as out:
            json.dump(rows, out, indent=2)
            out.write("\n")
    finally:
        await asyncio.gather(*(_stop(process) for process in processes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="private job 4083376 results directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.output.mkdir(exist_ok=False)
    asyncio.run(measure(args.reference, args.output))


if __name__ == "__main__":
    main()
