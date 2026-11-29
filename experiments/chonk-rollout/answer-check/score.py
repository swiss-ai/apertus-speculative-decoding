"""Score numeric answers on Chonk development round 6 from the private rollout records."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean

DEVELOPMENT_ROUNDS = {0, 2, 4, 6}
SAMPLES = 16
INTEGER = re.compile(r"[+-]?[0-9]+")
LABELS = ("correct", "different_integer", "no_box", "invalid_box")
SEED = 20261129


def last_box(text, expected):
    start = text.rfind(r"\boxed")
    if start < 0:
        return "no_box"
    # A malformed last box must not fall back to an earlier number from the reasoning.
    match = re.match(r"\\boxed\s*\{\s*([+-]?[0-9]+)\s*\}", text[start:])
    if not match:
        return "invalid_box"
    return "correct" if int(match[1]) == expected else "different_integer"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def score_cell(cell, manifest_path, tokenizer_path, expected_round=6):
    import tokenizers

    token = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    meta = json.loads((cell / "metadata.json").read_text())
    summary = json.loads((cell / "summary.json").read_text())
    if (
        not summary["passed"]
        or summary["n_ok"] != SAMPLES**2
        or meta["round"] != expected_round
        or expected_round not in DEVELOPMENT_ROUNDS
    ):
        raise ValueError("Expected the specified complete 256-request development round")
    if meta["prompts_sha256"] != digest(manifest_path) or meta["tokenizer_sha256"] != digest(
        tokenizer_path
    ):
        raise ValueError("Inputs do not match the original cell")
    prompts = json.loads(manifest_path.read_text())["prompts"][
        16 * expected_round : 16 * (expected_round + 1)
    ]
    eligible = {p["idx"]: p["ground_truth"] for p in prompts}
    if len(eligible) != SAMPLES or any(
        not INTEGER.fullmatch(str(v).strip()) for v in eligible.values()
    ):
        raise ValueError("Expected 16 integer reference answers")
    records = cell / "requests.jsonl"
    seen = set()
    by_prompt = {idx: Counter() for idx in eligible}
    for line in records.read_text().splitlines():
        row = json.loads(line)
        idx, sample = row["prompt_idx"], row["sample"]
        key = (idx, sample)
        if (
            idx not in eligible
            or sample not in range(SAMPLES)
            or key in seen
            or row["error"]
            or row["seed"] != SEED + SAMPLES * idx + sample
        ):
            raise ValueError("Unexpected request, seed or duplicate sample")
        seen.add(key)
        ids = row["output_ids"]
        if len(ids) != row["completion_tokens"] or row["finish_reason"] not in ("stop", "length"):
            raise ValueError("Invalid generated records")
        label = last_box(token.decode(ids, skip_special_tokens=False), int(eligible[idx]))
        counts = by_prompt[idx]
        counts[label] += 1
        counts[row["finish_reason"]] += 1
        if label == "correct" and row["finish_reason"] == "stop":
            counts["correct_and_stopped"] += 1
    if len(seen) != SAMPLES**2:
        raise ValueError("Missing request records")
    keys = (*LABELS, "stop", "length", "correct_and_stopped")
    return dict(
        cell=cell.name,
        arm=cell.parent.name,
        run=cell.parent.parent.name,
        round=expected_round,
        seed_base=SEED,
        tokenizers_version=tokenizers.__version__,
        manifest_sha256=digest(manifest_path),
        tokenizer_sha256=digest(tokenizer_path),
        requests_sha256=digest(records),
        mask=meta["mask"],
        totals={k: sum(v[k] for v in by_prompt.values()) for k in keys},
        by_prompt={i: {k: v[k] for k in keys} for i, v in by_prompt.items()},
    )


def compare(left, right):
    keys = ("round", "seed_base", "manifest_sha256", "tokenizer_sha256", "tokenizers_version")
    if (
        any(left[k] != right[k] for k in keys)
        or left["by_prompt"].keys() != right["by_prompt"].keys()
    ):
        raise ValueError("Cells do not share prompts, tokenizer and seed protocol")
    result = {}
    for measure in ("correct", "correct_and_stopped", "length"):
        diffs = [
            (right["by_prompt"][i][measure] - left["by_prompt"][i][measure]) / SAMPLES
            for i in sorted(left["by_prompt"], key=int)
        ]
        rng = random.Random(SEED)
        draws = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(10000))
        result[measure] = dict(
            right_minus_left=mean(diffs), prompt_bootstrap_95pct=[draws[249], draws[9749]]
        )
    return dict(
        left=[left[k] for k in ("run", "arm", "cell")],
        right=[right[k] for k in ("run", "arm", "cell")],
        contrast=result,
        bootstrap_draws=10000,
        bootstrap_seed=SEED,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cli = sub.add_parser("cell")
    for name in ("cell", "manifest", "tokenizer", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--round", type=int, choices=sorted(DEVELOPMENT_ROUNDS), default=6)
    cli = sub.add_parser("compare")
    for name in ("left", "right", "output"):
        cli.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.action == "cell":
        report = score_cell(args.cell, args.manifest, args.tokenizer, args.round)
    else:
        report = compare(json.loads(args.left.read_text()), json.loads(args.right.read_text()))
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
