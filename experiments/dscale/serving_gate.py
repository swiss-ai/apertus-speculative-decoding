"""Lock operating widths on development cohorts and apply the serving trial gate."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from budget_sweep import WIDTH
from engine_profile import DCUT_WIDTHS, WORKLOADS, sha256

POLICY_UNIFORM = "uniform"
POLICY_DCUT = "dcut"
CORRECTED_GAIN_THRESHOLD = 0.05


def jsonl(path):
    with path.open() as file:
        for line in file:
            yield json.loads(line)


def load_profile(path, candidate):
    groups = defaultdict(list)
    controls = {}
    policies = {POLICY_DCUT, POLICY_UNIFORM, candidate}
    files = [row for row in jsonl(path) if row["policy"] in policies]

    def completions(row):
        tokens = row.get("visible_token_sha256", row["token_sha256"])
        reasons = row.get("finish_reasons", [None] * len(tokens))
        return list(zip(tokens, reasons, strict=True))

    for row in files:
        k = row["workload"], row["live"], row["width"]
        if row["executed_target_tokens"] != row["live"] * row["width"] or row["steps"] < 1:
            raise ValueError(f"profiling cell has invalid verifier shape: {k}")
        groups[(*k, row["policy"])].append(row["total_ms"]["median"])
        if row["width"] == 1 and row["policy"] == POLICY_UNIFORM:
            key = row["workload"], row["live"], row["repeat"]
            if key in controls:
                raise ValueError(f"duplicate width-one control: {key}")
            controls[key] = completions(row)
    expected = {
        (workload, live, width, policy)
        for workload in WORKLOADS
        for live in range(1, 9)
        for width in range(1, WIDTH + 1)
        for policy in policies
    }
    if not expected <= groups.keys() or len({len(samples) for samples in groups.values()}) != 1:
        raise ValueError("incomplete or uneven coverage of budget, live-count, and policy cells")
    mismatch = Counter()
    for row in files:
        match = controls[row["workload"], row["live"], row["repeat"]]
        observed = completions(row)
        misses = sum(a != b for a, b in zip(observed, match, strict=True))
        if misses:
            mismatch[row["policy"]] += misses
    shape_ok = any(row["policy"] == POLICY_DCUT and row["ragged_steps"] for row in files)
    return {key: float(np.median(samples)) for key, samples in groups.items()}, mismatch, shape_ok


def read_cohorts(directory, model, scope):
    paths = [directory / f"{model}-{scope}-{workload}-cohorts.jsonl" for workload in WORKLOADS]
    rows = [
        (workload, row)
        for workload, path in zip(WORKLOADS, paths, strict=True)
        for row in jsonl(path)
    ]
    if not rows:
        raise ValueError(f"empty cohorts for {model}/{scope}")
    return rows, {path.name: sha256(path) for path in paths}


def projected_rate(cohorts, profile, policy, width):
    committed, time_ms = 0, 0.0
    widths = Counter()
    for workload, row in cohorts:
        live = row["live"]
        if width is None:
            expected = row["dcut_expected_committed"]
            selected = max(
                DCUT_WIDTHS,
                key=lambda w: expected[w - 1] / profile[workload, live, w, POLICY_DCUT],
            )
        else:
            selected = width
        progress = live + row["accepted"][policy][selected - 1]
        committed += progress
        time_ms += profile[workload, live, selected, policy]
        widths[selected] += 1
    return {
        "committed": committed,
        "step_ms": time_ms,
        "useful_tokens_per_second": 1000 * committed / time_ms,
        "width_counts": dict(widths),
    }


def evaluate(cohorts, costs, candidate, width, fixed):
    return {
        "candidate": projected_rate(cohorts, costs, candidate, width),
        "tuned_dcut": projected_rate(cohorts, costs, POLICY_DCUT, None),
        "best_fixed": projected_rate(cohorts, costs, POLICY_UNIFORM, fixed),
    }


def select(args):
    costs, mismatches, shape_ok = load_profile(args.profile, args.candidate)
    cohorts, digests = read_cohorts(args.cohorts, args.model, "all")

    def best(width_policy):
        return max(
            range(1, WIDTH + 1),
            key=lambda w: projected_rate(cohorts, costs, width_policy, w)[
                "useful_tokens_per_second"
            ],
        )

    width, fixed = best(args.candidate), best(POLICY_UNIFORM)
    return {
        "model": args.model,
        "candidate": args.candidate,
        "width": width,
        "fixed_width": fixed,
        "development_cohort_sha256": digests,
        "profile_sha256": sha256(args.profile),
        "profile_greedy_mismatches_from_width_one": mismatches,
        "observed_ragged_dcut": shape_ok,
        "development_estimates": evaluate(cohorts, costs, args.candidate, width, fixed),
        "decision": {
            "minimum_gain_exclusive": CORRECTED_GAIN_THRESHOLD,
            "replay_correction": "worse of all-cohort and reference-stable confirmation gains",
            "comparison": "stronger of runtime-tuned D-cut and development-selected fixed width",
            "time": "median engine step by target, workload, active count, policy and width",
        },
    }


def confirm(args):
    frozen = json.loads(args.settings.read_text())
    if sha256(args.profile) != frozen["profile_sha256"]:
        raise ValueError("the profile differs from the frozen development profile")
    candidate = frozen["candidate"]
    costs, mismatches, shape_ok = load_profile(args.profile, candidate)
    checks = json.loads(args.compatibility.read_text())[frozen["model"]]
    estimates, file_manifest = {}, {}
    for scope in ("all", "reference_stable"):
        cohorts, digests = read_cohorts(args.cohorts, frozen["model"], scope)
        file_manifest.update(digests)
        rates = evaluate(cohorts, costs, candidate, frozen["width"], frozen["fixed_width"])
        speeds = {key: value["useful_tokens_per_second"] for key, value in rates.items()}
        estimates[scope] = {
            **rates,
            "gain_over_tuned_dcut": speeds["candidate"] / speeds["tuned_dcut"] - 1,
            "gain_over_best_fixed": speeds["candidate"] / speeds["best_fixed"] - 1,
        }
    gain = min(
        value[key]
        for value in estimates.values()
        for key in ("gain_over_tuned_dcut", "gain_over_best_fixed")
    )
    pass_greedy = checks.get("natural_stop_exact", checks["greedy_exact"]) and not mismatches
    pass_shape = checks["ragged_forward"] and shape_ok
    eligible = pass_greedy and pass_shape
    return {
        "frozen_settings_sha256": sha256(args.settings),
        "profile_sha256": sha256(args.profile),
        "compatibility_sha256": sha256(args.compatibility),
        "confirmation_cohort_sha256": file_manifest,
        "confirmation_estimates": estimates,
        "corrected_gain": gain,
        "minimum_gain_exclusive": CORRECTED_GAIN_THRESHOLD,
        "pass_greedy": pass_greedy,
        "pass_shape": pass_shape,
        "advance_to_c8_trial": gain > CORRECTED_GAIN_THRESHOLD if eligible else None,
        "decision_status": "evaluated" if eligible else "unevaluable",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    pick = subparsers.add_parser("select")
    pick.add_argument("--model", choices=("4b", "8b"), required=True)
    pick.add_argument("--candidate", required=True)
    gate = subparsers.add_parser("confirm")
    gate.add_argument("--settings", type=Path, required=True)
    gate.add_argument("--compatibility", type=Path, required=True)
    for action in (pick, gate):
        action.add_argument("--cohorts", type=Path, required=True)
        action.add_argument("--profile", type=Path, required=True)
        action.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = select(args) if args.operation == "select" else confirm(args)
    with args.output.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
