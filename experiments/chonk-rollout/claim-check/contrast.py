"""Pair reward counts by distinct prompt within an original or replication cohort."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

SEED = 20261129
MEASURES = ("official_claim_shaped_correct", "official_claim_unshaped_correct", "boxed_correct")


def contrast(cells):
    counts = {"snapshot": {}, "recover": {}}
    totals = {arm: Counter() for arm in counts}
    for cell in cells:
        arm = cell["arm"]
        totals[arm].update(cell["totals"])
        for prompt, values in cell["by_prompt"].items():
            counts[arm].setdefault((cell["round"], int(prompt)), Counter()).update(values)
    prompts = sorted(counts["snapshot"])
    if not prompts or counts["snapshot"].keys() != counts["recover"].keys():
        raise ValueError("unmatched prompt identities")
    n = {arm: {r["requests"] for r in d.values()} for arm, d in counts.items()}
    if n["snapshot"] != n["recover"] or len(n["snapshot"]) != 1:
        raise ValueError("unbalanced prompt counts")
    draws_per_prompt = n["snapshot"].pop()
    metrics = {}
    for key in MEASURES:
        d = [
            (counts["recover"][p][key] - counts["snapshot"][p][key]) / draws_per_prompt
            for p in prompts
        ]
        rng = random.Random(SEED)
        boot = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(10000))
        metrics[key] = {
            "recover_minus_snapshot": sum(d) / len(d),
            "prompt_bootstrap_95pct": [boot[249], boot[9749]],
        }
    return {
        "unique_prompts": len(prompts),
        "draws_per_prompt_per_arm": draws_per_prompt,
        "totals": totals,
        "metrics": metrics,
        "bootstrap_draws": 10000,
        "bootstrap_seed": SEED,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("counts", type=Path)
    cli.add_argument("new_output", type=Path)
    args = cli.parse_args()
    src = json.loads(args.counts.read_text())
    result = contrast(src["cells"])
    with args.new_output.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
