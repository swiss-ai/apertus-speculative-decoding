"""Generate the native 70B reasoning response to every user turn in a frozen OPB part.

An immutable attempt stores one complete conversation per line. After a job is
interrupted, a fresh attempt reuses only newline-terminated complete records.
The Slurm launcher serializes attempts for the same part.
"""

import argparse
import asyncio
import collections
import hashlib
import json
import os
import re
import time
from pathlib import Path


CLARIDEN_IMAGE_SHA256 = "f5fc017ff794fa8d80b73dd9a788028a1872dbfc2e21c0de043fb7738c11a0b5"
MODEL_REVISION = "aeba489e0809b4d72f8fc69701af66cd545f7ec3"
MAX_CONTEXT = 262144
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 8192}
SMOKE = [{"role": "user", "content": "Compute 17 multiplied by 23. Work it out, then state the final answer clearly."}]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_prompts(path, limit, counts=None):
    rows = {}
    with path.open() as stream:
        for line in stream:
            if limit and len(rows) == limit:
                break
            row = json.loads(line)
            key = row["id"]
            if not re.fullmatch(r"opb-\d{7}", key) or key in rows:
                raise ValueError(f"invalid or repeated source id {key}")
            turns = []
            for msg in row["conversations"]:
                role, content = msg["from"], msg["value"]
                if counts is not None and role in ("human", "user"):
                    counts["literal_user_turns"] += 1
                    counts["empty_user_turns"] += not bool(content)
                if role in ("human", "user", "system") and content:
                    turns.append({"role": "system" if role == "system" else "user", "content": content})
                elif role not in ("human", "user", "system", "assistant", "gpt", "model"):
                    raise ValueError(f"unsupported source role {role!r} in {key}")
            if not any(t["role"] == "user" for t in turns):
                raise ValueError(f"no user turn in {key}")
            rows[key] = turns
    return rows


def read_attempts(out, expected, contract):
    done = set()
    counts = collections.Counter()
    for path in sorted(out.glob("attempt-*.jsonl")):
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    continue  # a killed write at EOF, never append to this file
                item = json.loads(line)
                key, rows = item["primary_id"], item["rows"]
                if item["contract"] != contract or key in done or key not in expected:
                    raise ValueError(f"attempt identity mismatch in {path} for {key}")
                ids = [r["id"] for r in rows]
                if ids != [f"{key}_gen{i}" for i in range(expected[key])]:
                    raise ValueError(f"incomplete or repeated turns in {path} for {key}")
                for row in rows:
                    counts["accounted_turns"] += 1
                    counts["max_rendered_prompt_tokens"] = max(counts["max_rendered_prompt_tokens"], row["prompt_tokens"])
                    counts["unclean_ancestor_turns"] += row["ancestor_incomplete"]
                    if row["status"] != "generated":
                        counts[row["status"]] += 1
                        continue
                    counts["rows"] += 1
                    counts["completion_tokens"] += len(row["input_ids"]) - row["prompt_tokens"]
                    counts["with_inner_prefix"] += row["reasoning_started"]
                    counts["with_inner_suffix"] += row["reasoning_finished"]
                    counts["length_capped"] += row["finish_reason"] == "length"
                    counts["answer_incomplete"] += not row["answer_complete"]
                    counts["context_limited_requests"] += row["max_tokens"] < SAMPLING["max_tokens"]
                done.add(key)
    return done, counts


def visible(ids, tokenizer, start, end):
    if end in ids:
        ids = ids[ids.index(end) + 1:]
    elif start in ids:
        ids = []
    return tokenizer.decode(ids, skip_special_tokens=True)


async def post(session, route, payload):
    import aiohttp

    for attempt in range(4):
        try:
            async with session.post("http://127.0.0.1:8000" + route, json=payload) as response:
                if response.status in (429, 500, 502, 503, 504):
                    raise ConnectionError(f"HTTP {response.status}")
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}: {(await response.text())[:500]}")
                return await response.json()
        except (ConnectionError, aiohttp.ClientConnectionError, asyncio.TimeoutError):
            if attempt == 3:
                raise
            await asyncio.sleep(2 ** attempt)


async def smoke(session, tokenizer, model, start, end, out):
    template = (model / "chat_template.jinja").read_text()
    records = []
    for mode in (False, True):
        kwargs = {"enable_thinking": mode}
        native = tokenizer.apply_chat_template(SMOKE, tokenize=False, chat_template=template,
                                               add_generation_prompt=True, **kwargs)
        expected = tokenizer.encode(native, add_special_tokens=False)
        base = {"model": str(model), "messages": SMOKE, "chat_template_kwargs": kwargs,
                "add_generation_prompt": True}
        rendered = await post(session, "/tokenize", base)
        data = await post(session, "/v1/chat/completions", {
            **base, "temperature": 0, "seed": 1, "max_tokens": 2048,
            "return_token_ids": True, "skip_special_tokens": False,
        })
        choice = data["choices"][0]
        ids = choice["token_ids"]
        opened, closed = start in ids, end in ids
        checks = {
            "native": f"Deliberation: {'enabled' if mode else 'disabled'}\n" in native,
            "same_tokens": expected == rendered["tokens"] == data["prompt_token_ids"],
            "correct": bool(re.search(r"\b391\b", visible(ids, tokenizer, start, end))),
            "reasoning": ((opened and closed and ids.index(end) > ids.index(start) + 1)
                          if mode else not opened and not closed),
            "finish": choice["finish_reason"] == "stop",
        }
        records.append({"mode": mode, "prompt_ids": expected, "completion_ids": ids, "checks": checks})
    out.write_text(json.dumps(records, indent=2))
    if records[0]["prompt_ids"] == records[1]["prompt_ids"] or not all(
        all(r["checks"].values()) for r in records
    ):
        raise ValueError(f"native reasoning probe failed: {[r['checks'] for r in records]}")


def native_ids(tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return tokenizer.encode(text, add_special_tokens=False)


def sealed_outputs(out):
    return {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in sorted(out.glob("attempt-*.jsonl"))}


def verify_ready(out, part):
    ready = json.loads((out / "READY.json").read_text())
    if (not ready["attempts"] or ready["attempts"] != sealed_outputs(out)
            or ready["source_sha256"] != digest(part)):
        raise ValueError(f"sealed attempt or source digest mismatch for {out}")
    return ready


async def generate(session, key, turns, tokenizer, model, start, end, context=MAX_CONTEXT):
    messages, rows = [], []
    ancestor_incomplete = False
    context_blocked = False
    for turn in turns:
        messages.append(turn)
        if turn["role"] == "system":
            continue
        idx = len(rows)
        base = {"id": f"{key}_gen{idx}", "primary_id": key, "ancestor_incomplete": ancestor_incomplete}
        if context_blocked:
            rows.append({**base, "status": "context_blocked_ancestor", "prompt_tokens": 0})
            continue
        expected = await asyncio.to_thread(native_ids, tokenizer, messages)
        remaining = context - len(expected)
        if remaining <= 0:
            rows.append({**base, "status": "context_exhausted", "prompt_tokens": len(expected)})
            context_blocked = ancestor_incomplete = True
            continue
        cap = min(SAMPLING["max_tokens"], remaining)
        seed = int.from_bytes(hashlib.sha256(f"{key}/{idx}".encode()).digest()[:4], "big") >> 1
        data = await post(session, "/v1/chat/completions", {
            **SAMPLING, "model": str(model), "messages": messages, "seed": seed, "max_tokens": cap,
            "return_token_ids": True, "skip_special_tokens": False,
            "chat_template_kwargs": {"enable_thinking": True},
        })
        choice = data["choices"][0]
        p, c = data["prompt_token_ids"], choice["token_ids"]
        reason = choice["finish_reason"]
        if (p != expected or not p or not c or len(c) > cap or reason not in ("stop", "length")
                or (len(p), len(c)) != (data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"])):
            raise ValueError(f"incomplete response or native prompt mismatch for {key}_gen{idx}")
        answer = visible(c, tokenizer, start, end)
        complete = reason == "stop" and bool(answer.strip()) and ((start in c) == (end in c))
        rows.append({**base, "status": "generated", "input_ids": p + c, "prompt_tokens": len(p),
                     "finish_reason": reason, "seed": seed, "max_tokens": cap, "answer_complete": complete,
                     "reasoning_started": start in c, "reasoning_finished": end in c})
        ancestor_incomplete |= not complete
        messages.append({"role": "assistant", "content": answer})
    return rows


async def run(args):
    if args.verify_only:
        verify_ready(args.out, args.part)
        return

    import aiohttp
    from transformers import AutoTokenizer

    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.model / ".revision").read_text().strip() != MODEL_REVISION:
        raise ValueError("unexpected target revision")
    identity = {"model_revision": MODEL_REVISION, "sampling": SAMPLING, "mode": "on",
                "source_sha256": digest(args.part), "limit": args.limit,
                "template_sha256": digest(args.model / "chat_template.jinja"),
                "client_sha256": digest(Path(__file__)), "context_length": MAX_CONTEXT,
                "image_sha256": args.image_sha256}
    if args.image_sha256 != CLARIDEN_IMAGE_SHA256:
        if not args.native_model_sha256:
            raise ValueError("a different image requires its native model source digest")
        identity["native_model_sha256"] = args.native_model_sha256
        identity["tokenizer_sha256"] = digest(args.model / "tokenizer.json")
        identity["model_config_sha256"] = digest(args.model / "config.json")
    contract = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    source_counts = collections.Counter()
    prompts = load_prompts(args.part, args.limit, source_counts)
    expected = {k: sum(t["role"] == "user" for t in v) for k, v in prompts.items()}
    done, _ = read_attempts(args.out, expected, contract)
    if not prompts:
        raise ValueError("empty input part")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    start, end = tokenizer.convert_tokens_to_ids(["<|inner_prefix|>", "<|inner_suffix|>"])
    if start == end or tokenizer.unk_token_id in {start, end}:
        raise ValueError("missing native reasoning delimiters")
    attempt = f"{os.environ.get('SLURM_JOB_ID', 'local')}-{time.time_ns()}"
    queue = iter((k, v) for k, v in prompts.items() if k not in done)
    failures = 0
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800),
                                     connector=aiohttp.TCPConnector(limit=args.concurrency)) as session:
        await smoke(session, tokenizer, args.model, start, end, args.out / f"native-probe-{attempt}.json")
        generation_start = time.monotonic()
        with (args.out / f"attempt-{attempt}.jsonl").open("x") as results, (
            args.out / f"errors-{attempt}.jsonl"
        ).open("x") as errors:
            async def worker():
                nonlocal failures
                for key, turns in queue:
                    try:
                        rows = await generate(session, key, turns, tokenizer, args.model, start, end)
                    except Exception as exc:
                        errors.write(json.dumps({"id": key, "error": repr(exc)}) + "\n")
                        errors.flush()
                        failures += 1
                        if failures >= 32:
                            raise RuntimeError("32 conversations failed; inspect the restricted error log") from exc
                        continue
                    results.write(json.dumps({"primary_id": key, "contract": contract, "rows": rows},
                                             separators=(",", ":")) + "\n")
                    results.flush()
            await asyncio.gather(*(worker() for _ in range(args.concurrency)))
    completed, counts = read_attempts(args.out, expected, contract)
    if completed != set(prompts):
        raise ValueError(f"incomplete part: {len(prompts) - len(completed)} conversations missing")
    report = {**identity, **counts, **source_counts, "attempts": sealed_outputs(args.out),
              "covered_ids_sha256": hashlib.sha256(("\n".join(sorted(completed)) + "\n").encode()).hexdigest(),
              "contract": contract, "conversations": len(completed),
              "expected_turns": sum(expected.values()), "job": os.environ.get("SLURM_JOB_ID"),
              "generation_seconds_this_attempt": time.monotonic() - generation_start,
              "seconds_this_attempt": time.monotonic() - started, "previously_done": len(done)}
    temporary = args.out / f"ready-{attempt}.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.out / "READY.json")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--part", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--image-sha256", default=CLARIDEN_IMAGE_SHA256)
    parser.add_argument("--native-model-sha256")
    asyncio.run(run(parser.parse_args()))
