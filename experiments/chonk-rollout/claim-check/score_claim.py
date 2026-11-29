"""Offline evaluation of Chonk's structured claim rewards on existing token IDs."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

from apertus2_format import frame_text, parse_output
from official_worker import HFVerifyWorker
from score import SEED, last_box
from tokenizers import Tokenizer

WAIT = 12
EOS = 2
SAMPLES = 16


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint_canary(target, grader, forbidden):
    from apertus2_format import _get_encoding
    from apertus_common import Claim, Reply, Wait

    encoding = _get_encoding(str(target))
    if encoding.generation_constraints.eos_token_id != WAIT or set(
        encoding.generation_constraints.forbidden_token_ids
    ) != set(forbidden):
        raise ValueError("unexpected terminal token or mask configuration")
    ids = encoding.encode_items(
        [Claim(payload="41"), Claim(payload="42"), Reply(payload="wrong"), Wait()]
    )
    positive = parse_output(str(target), ids, truncated=False)
    negative = parse_output(str(target), ids[:-2], truncated=True)
    if (
        positive.claim != "42"
        or positive.reply != "wrong"
        or not negative.truncated
        or negative.claim is not None
    ):
        raise ValueError("structured parser canary failed")
    if grader.verify(["42", "41", ""], ["42"] * 3, math_verify_impl="hf_math_verify") != [1, 0, 0]:
        raise ValueError("Math-Verify canary failed")


def score_one(args):
    cell, target, run, expected_round = args
    data = run / "prompts.json"
    tokenizer = target / "tokenizer.json"
    rows_path = cell / "requests.jsonl"
    meta = json.loads((cell / "metadata.json").read_text())
    summary = json.loads((cell / "summary.json").read_text())
    manifest = json.loads(data.read_text())
    raw_tokenizer = Tokenizer.from_file(str(tokenizer))
    if (
        meta["round"] != expected_round
        or meta["prompts_sha256"] != digest(data)
        or meta["tokenizer_sha256"] != digest(tokenizer)
        or meta["stop_token_ids"] != [WAIT]
        or meta["mask"] != "on"
        or not summary["passed"]
        or summary["n_ok"] != SAMPLES * SAMPLES
    ):
        raise ValueError("workload identity or completion differs from the intended cell")
    prompts = manifest["prompts"][expected_round * SAMPLES : (expected_round + 1) * SAMPLES]
    expected = {p["idx"]: str(p["ground_truth"]) for p in prompts}
    per_prompt = {idx: Counter() for idx in expected}
    seen = set()
    grader = HFVerifyWorker()
    checkpoint_canary(target, grader, meta["forbidden_ids"])
    with rows_path.open() as f:
        for line in f:
            row = json.loads(line)
            idx, sample = row["prompt_idx"], row["sample"]
            key = idx, sample
            ids = row["output_ids"]
            finish = row["finish_reason"]
            if (
                idx not in expected
                or key in seen
                or sample not in range(SAMPLES)
                or row["seed"] != SEED + SAMPLES * idx + sample
                or row["error"]
                or row["status"] != 200
                or len(ids) != row["completion_tokens"]
                or finish not in ("length", "stop")
                or row["forbidden_count"] != 0
            ):
                raise ValueError("invalid or duplicate request")
            seen.add(key)
            counts = per_prompt[idx]
            counts["requests"] += 1
            counts[finish] += 1
            terminal = (
                "wait" if ids and ids[-1] == WAIT else "eos2" if ids and ids[-1] == EOS else "other"
            )
            counts[f"{finish}_ends_{terminal}"] += 1
            counts["nonterminal_wait"] += int(WAIT in ids[:-1])
            truncated = finish == "length"
            parsed = parse_output(str(target), ids, truncated=truncated)
            if parsed.truncated != truncated:
                raise ValueError("parser lost truncation state")
            answer = frame_text(parsed, "claim")
            counts["parse_error"] += int(parsed.error is not None)
            counts["wellformed"] += int(parsed.error is None)
            counts["nonempty_claim"] += int(bool(answer))
            counts["length_with_claim"] += int(truncated and bool(answer))
            counts["stopped_with_claim"] += int(not truncated and bool(answer))
            verification = grader.verify(
                [answer], [expected[idx]], math_verify_impl="hf_math_verify"
            )[0]
            if verification not in (0, 1):
                raise ValueError("nonbinary Math-Verify outcome")
            raw_credit = int(verification)
            shaped = 0 if truncated else raw_credit
            boxed = int(
                last_box(raw_tokenizer.decode(ids, skip_special_tokens=False), int(expected[idx]))
                == "correct"
            )
            counts["official_claim_unshaped_correct"] += raw_credit
            counts["official_claim_shaped_correct"] += shaped
            counts["boxed_correct"] += boxed
            counts["shaped_claim_only"] += int(shaped and not boxed)
            counts["boxed_only"] += int(boxed and not shaped)
    if len(seen) != SAMPLES**2:
        raise ValueError("missing request")
    totals = Counter()
    for counts in per_prompt.values():
        totals.update(counts)
    return {
        "run": run.name,
        "arm": cell.parent.name,
        "cell": cell.name,
        "round": expected_round,
        "request_sha256": digest(rows_path),
        "tokenizer_sha256": digest(tokenizer),
        "manifest_sha256": digest(data),
        "totals": dict(totals),
        "by_prompt": per_prompt,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("new_output", type=Path)
    cli.add_argument("--cpus", type=int, default=4)
    args = cli.parse_args()
    cells = []
    for arm in ("snapshot", "recover"):
        if args.run.name == "run-4065749":
            cells.extend((args.run / arm / f"{i}-on", args.target, args.run, 6) for i in (1, 2))
        elif args.run.name == "run-4065983":
            cells.extend(
                (args.run / arm / f"round-{i}-on", args.target, args.run, i) for i in (0, 2, 4)
            )
        else:
            raise ValueError("unknown study allocation")
    with ProcessPoolExecutor(max_workers=args.cpus) as pool:
        records = list(pool.map(score_one, cells))
    result = {
        "packages": {
            p: version(p)
            for p in (
                "apertus-common",
                "transformers",
                "tokenizers",
                "math-verify",
                "latex2sympy2-extended",
            )
        },
        "cells": records,
    }
    with args.new_output.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
