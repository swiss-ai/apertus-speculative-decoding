"""Lock operating widths on development cohorts and apply the serving trial gate."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from budget_sweep import WIDTH
from engine_profile import DCUT_WIDTHS, WORKLOADS, sha256
from profile_audit import audit_profile

POLICY_UNIFORM = "uniform"
POLICY_DCUT = "dcut"
CORRECTED_GAIN_THRESHOLD = 0.05


def jsonl(path):
    with path.open() as file:
        for line in file:
            yield json.loads(line)


def load_profile(path, candidate, prompt_digests=None):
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
        if prompt_digests is not None:
            expected = sorted(prompt_digests[row["workload"]][: row["live"]])
            if row["prompt_sha256"] != expected:
                raise ValueError(f"profiling cell differs from frozen development prompts: {k}")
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


def replay_factors(args):
    diagnostic = json.loads(args.replay_diagnostic.read_text())
    inputs = {
        "profile_sha256": args.profile,
        "profile_config_sha256": args.profile.parent / "metadata.json",
        "study_freeze_sha256": args.study_freeze,
        "development_manifest_sha256": args.development_trace_manifest,
    }
    for key, path in inputs.items():
        if path is None or diagnostic.get(key) != sha256(path):
            raise ValueError(f"development replay diagnostics differ from {key}")
    groups = defaultdict(list)
    for row in diagnostic["metrics"]:
        key = row["workload"], row["live"], row["width"], row["policy"]
        groups[key].append(row["observed_over_replay"])
    return {
        key: float(np.median(values))
        for key, values in groups.items()
        if all(value is not None and np.isfinite(value) and value > 0 for value in values)
    }


def projected_rate(cohorts, profile, policy, width, *, realization=None, upper=False):
    committed, time_ms = 0, 0.0
    widths = Counter()
    missing = set()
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
        key = workload, live, selected, policy
        progress = live + row["accepted"][policy][selected - 1]
        if realization is not None:
            factor = realization.get(key)
            if factor is None:
                missing.add(key)
            else:
                progress *= max(1.0, factor) if upper else min(1.0, factor)
        committed += progress
        time_ms += profile[key]
        widths[selected] += 1
    rate = 1000 * committed / time_ms if not missing else None
    return {
        "committed": committed if not missing else None,
        "step_ms": time_ms,
        "projected_committed_tokens_per_second": rate,
        "width_counts": dict(widths),
        "missing_replay_cells": sorted(missing),
        "missing_replay_cell_count": len(missing),
    }


def evaluate(cohorts, costs, candidate, width, fixed, *, realization=None):
    return {
        "candidate": projected_rate(cohorts, costs, candidate, width, realization=realization),
        "tuned_dcut": projected_rate(
            cohorts, costs, POLICY_DCUT, None, realization=realization, upper=True
        ),
        "best_fixed": projected_rate(
            cohorts, costs, POLICY_UNIFORM, fixed, realization=realization, upper=True
        ),
    }


def gains(rates):
    speeds = {key: value["projected_committed_tokens_per_second"] for key, value in rates.items()}
    return {
        f"gain_over_{baseline}": speeds["candidate"] / speeds[baseline] - 1
        if speeds["candidate"] is not None and speeds[baseline] is not None
        else None
        for baseline in ("tuned_dcut", "best_fixed")
    }


def select(args):
    if args.cohorts.resolve() != args.study_freeze.parent.resolve():
        raise ValueError("selection cohorts must come from the sealed development freeze")
    receipt, prompts, _ = audit_profile(args, args.model, args.candidate)
    costs, mismatches, shape_ok = load_profile(args.profile, args.candidate, prompts)
    cohorts, digests = read_cohorts(args.cohorts, args.model, "all")

    def best(width_policy):
        return max(
            range(1, WIDTH + 1),
            key=lambda w: projected_rate(cohorts, costs, width_policy, w)[
                "projected_committed_tokens_per_second"
            ],
        )

    width, fixed = best(args.candidate), best(POLICY_UNIFORM)
    diagnostic = args.replay_diagnostic
    if diagnostic:
        replay_factors(args)
    return {
        "model": args.model,
        "candidate": args.candidate,
        "width": width,
        "fixed_width": fixed,
        "development_cohort_sha256": digests,
        "selection_inputs": "frozen development fit, cohorts and measured costs",
        "profile_audit": receipt,
        "profile_sha256": sha256(args.profile),
        "replay_diagnostic_sha256": sha256(diagnostic) if diagnostic else None,
        "profile_greedy_mismatches_from_width_one": mismatches,
        "observed_ragged_dcut": shape_ok,
        "development_estimates": evaluate(cohorts, costs, args.candidate, width, fixed),
        "decision": {
            "minimum_gain_exclusive": CORRECTED_GAIN_THRESHOLD,
            "replay_correction": "development live/replay factor, capped at one for the candidate",
            "baseline_correction": "development live/replay factor, floored at one for baselines",
            "trajectory_sensitivity": "lower gain across all and reference-stable cohorts",
            "comparison": "stronger of runtime-tuned D-cut and development-selected fixed width",
            "time": "median engine step by target, workload, active count, policy and width",
        },
    }


def confirm(args):
    frozen = json.loads(args.settings.read_text())
    if sha256(args.profile) != frozen["profile_sha256"]:
        raise ValueError("the profile differs from the frozen development profile")
    candidate = frozen["candidate"]
    receipt, prompts, checks = audit_profile(args, frozen["model"], candidate)
    if receipt != frozen["profile_audit"]:
        raise ValueError("profile provenance differs from development selection")
    costs, mismatches, shape_ok = load_profile(args.profile, candidate, prompts)
    diagnostic = args.replay_diagnostic
    diagnostic_sha = sha256(diagnostic) if diagnostic else None
    if diagnostic_sha != frozen.get("replay_diagnostic_sha256"):
        raise ValueError("development replay diagnostics differ from the frozen settings")
    realization = replay_factors(args) if diagnostic else {}
    estimates, corrected, file_manifest = {}, {}, {}
    for scope in ("all", "reference_stable"):
        cohorts, digests = read_cohorts(args.cohorts, frozen["model"], scope)
        file_manifest.update(digests)
        rates = evaluate(cohorts, costs, candidate, frozen["width"], frozen["fixed_width"])
        estimates[scope] = {**rates, **gains(rates)}
        rates = evaluate(
            cohorts,
            costs,
            candidate,
            frozen["width"],
            frozen["fixed_width"],
            realization=realization,
        )
        corrected[scope] = {**rates, **gains(rates)}
    comparisons = [
        value[key]
        for value in corrected.values()
        for key in ("gain_over_tuned_dcut", "gain_over_best_fixed")
    ]
    gain = min(comparisons) if all(value is not None for value in comparisons) else None
    pass_greedy = checks.get("natural_stop_exact", checks["greedy_exact"]) and not mismatches
    pass_shape = checks["ragged_forward"] and shape_ok
    eligible = pass_greedy and pass_shape and gain is not None
    instrumented = receipt["phase_instrumentation"]
    needs_wall_only = eligible and instrumented and gain > CORRECTED_GAIN_THRESHOLD
    blockers = []
    if not pass_greedy:
        blockers.append("greedy_output_or_termination_difference")
    if not pass_shape:
        blockers.append("ragged_execution_unverified")
    if gain is None:
        blockers.append("missing_matched_development_replay_factors")
    if needs_wall_only:
        blockers.append("uninstrumented_wall_timing_required")
    return {
        "frozen_settings_sha256": sha256(args.settings),
        "profile_sha256": sha256(args.profile),
        "compatibility_sha256": sha256(args.compatibility),
        "confirmation_cohort_sha256": file_manifest,
        "confirmation_estimates": estimates,
        "corrected_confirmation_estimates": corrected,
        "replay_diagnostic_sha256": diagnostic_sha,
        "corrected_gain": gain,
        "minimum_gain_exclusive": CORRECTED_GAIN_THRESHOLD,
        "pass_greedy": pass_greedy,
        "pass_shape": pass_shape,
        "pass_replay_correction": gain is not None,
        "phase_instrumentation": instrumented,
        "trial_blockers": blockers,
        "advance_to_c8_trial": gain > CORRECTED_GAIN_THRESHOLD
        if eligible and not needs_wall_only
        else None,
        "decision_status": "wall_only_check_required"
        if needs_wall_only
        else "evaluated"
        if eligible
        else "unevaluable",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    pick = subparsers.add_parser("select")
    pick.add_argument("--model", choices=("4b", "8b"), required=True)
    pick.add_argument("--candidate", required=True)
    gate = subparsers.add_parser("confirm")
    gate.add_argument("--settings", type=Path, required=True)
    for action in (pick, gate):
        action.add_argument("--compatibility", type=Path, required=True)
        action.add_argument("--study-freeze", type=Path, required=True)
        action.add_argument("--split-manifest", type=Path, required=True)
        action.add_argument("--projection-manifest", type=Path, required=True)
        action.add_argument("--contract", type=Path, required=True)
        action.add_argument("--cohorts", type=Path, required=True)
        action.add_argument("--profile", type=Path, required=True)
        action.add_argument("--replay-diagnostic", type=Path)
        action.add_argument("--development-trace-manifest", type=Path)
        action.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = select(args) if args.operation == "select" else confirm(args)
    with args.output.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
