"""Compare recipe credit by distinct matched prompt, keeping repeat draws in the same cluster."""

import random
from collections import Counter
from statistics import mean

from matrix_inputs import (
    ARMS,
    BASELINE,
    BLOCKS,
    PAIRINGS,
    PROMPT_HASH,
    QUALITY_FLOOR,
    SAMPLES,
    SEED,
    TOKENIZER_HASH,
    read,
    require,
)

RECIPE = "official_claim_shaped_correct"
MEASURES = (RECIPE, "official_claim_unshaped_correct", "boxed_correct")
BOOTSTRAP_DRAWS = 10_000


def cell_grades(path, full, allocations):
    grades = read(path)
    require(grades["packages"]["math-verify"] == "0.9.0", "unexpected Math-Verify package version")
    cells = {}
    for record in grades["cells"]:
        block, arm = record["cell"], record["arm"]
        key = block, arm
        round_number = BLOCKS[block]
        require(
            key not in cells
            and record["round"] == round_number
            and record["run"] == "run-" + allocations[block]["job"]
            and record["manifest_sha256"] == PROMPT_HASH
            and record["tokenizer_sha256"] == TOKENIZER_HASH
            and record["request_sha256"] == full[block][arm]["request_sha256"],
            "grading record does not match the measured cell",
        )
        prompts = {int(k): Counter(v) for k, v in record["by_prompt"].items()}
        require(
            prompts.keys() == set(range(round_number * SAMPLES, (round_number + 1) * SAMPLES)),
            "unexpected prompt identities",
        )
        totals = Counter()
        for values in prompts.values():
            require(
                values["requests"] == SAMPLES
                and values["length"] + values["stop"] == SAMPLES
                and 0 <= values[RECIPE] <= values["stop"]
                and all(0 <= values[key] <= SAMPLES for key in MEASURES),
                "unexpected per-prompt counts",
            )
            totals.update(values)
        require(totals == Counter(record["totals"]), "cell totals differ from prompt counts")
        cells[key] = prompts
    require(cells.keys() == {(b, a) for b in BLOCKS for a in ARMS}, "grading matrix incomplete")
    return grades["packages"], cells


def clustered_counts(cells, blocks, arm):
    result = {}
    for block in blocks:
        for prompt, values in cells[block, arm].items():
            result.setdefault(prompt, Counter()).update(values)
    return result


def compare(left, right, candidate):
    prompts = sorted(left)
    require(left.keys() == right.keys() and prompts, "quality contrast needs paired prompts")
    require(all(left[p]["requests"] == right[p]["requests"] for p in prompts), "draw counts differ")
    sizes = Counter(left[p]["requests"] for p in prompts)
    rates = {}
    for metric in MEASURES:
        baseline = [left[p][metric] / left[p]["requests"] for p in prompts]
        measured = [right[p][metric] / right[p]["requests"] for p in prompts]
        delta = [x - y for x, y in zip(measured, baseline, strict=True)]
        rng = random.Random(SEED)
        boots = sorted(mean(rng.choices(delta, k=len(delta))) for _ in range(BOOTSTRAP_DRAWS))
        rates[metric] = {
            "left_count": sum(left[p][metric] for p in prompts),
            "right_count": sum(right[p][metric] for p in prompts),
            "left_prompt_mean": mean(baseline),
            "right_prompt_mean": mean(measured),
            "right_minus_left": mean(delta),
            "prompt_bootstrap_95pct": [boots[249], boots[9749]],
        }
    lo = rates[RECIPE]["prompt_bootstrap_95pct"][0]
    return {
        "paired_prompt_clusters": len(prompts),
        "draws_per_prompt_histogram": dict(sizes),
        "requests_per_arm": sum(s * n for s, n in sizes.items()),
        "metrics": rates,
        "passes_promotion_quality_gate": lo >= QUALITY_FLOOR if candidate else None,
    }


def quality_report(path, full, allocations):
    packages, cells = cell_grades(path, full, allocations)
    result = {
        "packages": packages,
        "method": "paired percentile bootstrap with equal weight per distinct prompt",
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": SEED,
        "cell_totals": {},
    }
    for block in BLOCKS:
        result["cell_totals"][block] = {}
        for arm in ARMS:
            totals = Counter()
            for v in cells[block, arm].values():
                totals.update(v)
            result["cell_totals"][block][arm] = dict(totals)
    for name, blocks in (
        ("pooled", list(BLOCKS)),
        ("round_6", tuple(BLOCKS)[:2]),
        ("rounds_0_2_4", tuple(BLOCKS)[2:]),
    ):
        counts = {a: clustered_counts(cells, blocks, a) for a in ARMS}
        result[name] = {
            f"{right}_vs_{left}": compare(
                counts[left],
                counts[right],
                name == "pooled" and left == BASELINE and right.startswith("compact-"),
            )
            for left, right in PAIRINGS
        }
    return result
