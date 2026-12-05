"""Check the native context boundary with the unchanged generator on synthetic text."""

import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp
from regenerate import MAX_CONTEXT, generate, native_ids
from transformers import AutoTokenizer


async def probe(model):
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    start, end = tokenizer.convert_tokens_to_ids(["<|inner_prefix|>", "<|inner_suffix|>"])
    turns = [{"role": "user", "content": "Record the following words: "}]

    target = MAX_CONTEXT - 1
    initial = len(native_ids(tokenizer, turns))
    # Space-separated repetitions tokenize individually; measure the template overhead.
    repeats = target - initial
    turns[0]["content"] += "cat" + " cat" * (repeats - 1)
    actual = len(native_ids(tokenizer, turns))
    if actual != target:
        turns[0]["content"] = "Record the following words: " + " ".join(
            ["cat"] * (repeats + target - actual)
        )
        actual = len(native_ids(tokenizer, turns))
    if actual != target:
        raise ValueError(f"Could not construct {target} native prompt tokens, rendered {actual}")

    timestamp = time.monotonic()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
        [row] = await generate(session, "opb-9999999", turns, tokenizer, model, start, end)
    prompt = row["prompt_tokens"]
    completion = len(row["input_ids"]) - prompt
    if prompt != target or completion != row["max_tokens"] or completion != 1:
        raise ValueError("Native launch failed to render and consume the final context slot.")
    print(json.dumps({
        "context_length": MAX_CONTEXT,
        "rendered_prompt_tokens": prompt,
        "completion_tokens": completion,
        "dynamic_max_tokens": row["max_tokens"],
        "finish_reason": row["finish_reason"],
        "seconds": time.monotonic() - timestamp,
    }))


if __name__ == "__main__":
    asyncio.run(probe(Path(sys.argv[1])))
