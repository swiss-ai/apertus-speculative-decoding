"""Check the last-boxed integer contrast across three independent development groups."""

import argparse
import json
from pathlib import Path

from score import compare

ROUNDS = (0, 2, 4)


def combined(groups, arm):
    records = [groups[n][arm] for n in ROUNDS]
    first = records[0]
    fields = (
        "run",
        "arm",
        "seed_base",
        "manifest_sha256",
        "tokenizer_sha256",
        "tokenizers_version",
        "mask",
    )
    if any(any(rec[k] != first[k] for k in fields) for rec in records):
        raise ValueError("Cells differ within arm")
    by_prompt = {}
    for n, rec in zip(ROUNDS, records, strict=True):
        if rec["round"] != n or rec["mask"] != "on" or rec["arm"] != arm:
            raise ValueError("Wrong condition or group")
        if set(by_prompt) & rec["by_prompt"].keys() or len(rec["by_prompt"]) != 16:
            raise ValueError("Expected disjoint 16-prompt groups")
        by_prompt.update(rec["by_prompt"])
    return {
        **first,
        "cell": "three development rounds",
        "round": list(ROUNDS),
        "by_prompt": by_prompt,
    }


def report(root):
    groups = {
        n: {
            arm: json.loads((root / f"{arm}-round-{n}-on.json").read_text())
            for arm in ("snapshot", "recover")
        }
        for n in ROUNDS
    }
    totals = {k: {arm: v["totals"] for arm, v in group.items()} for k, group in groups.items()}
    joint = compare(combined(groups, "snapshot"), combined(groups, "recover"))
    per_round = {n: compare(group["snapshot"], group["recover"]) for n, group in groups.items()}
    totals_per_arm = {
        arm: {
            key: sum(g[arm]["totals"][key] for g in groups.values())
            for key in groups[0][arm]["totals"]
        }
        for arm in ("snapshot", "recover")
    }
    return dict(
        rounds=ROUNDS,
        n_distinct_prompts=48,
        requests_per_arm=768,
        total_counts=totals_per_arm,
        group_counts=totals,
        combined=joint,
        per_round=per_round,
        input_hashes={
            n: {arm: x["requests_sha256"] for arm, x in g.items()} for n, g in groups.items()
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("score_directory", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("x") as f:
        json.dump(report(args.score_directory), f, indent=2, allow_nan=False)
        f.write("\n")
