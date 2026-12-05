"""Evaluate count predictions and equal-budget replay on the frozen DSpark holdout."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from cdf import BUDGETS, greedy_cases, write_json
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen-feedback"))
from replay import DEPTH, SLICES, exposure, load, replay  # noqa: E402


def fixed_steps(trace, k):
    pos = 0
    while pos < len(trace.prefix):
        remaining = len(trace.prefix) - pos
        accepted, observed = exposure(int(trace.prefix[pos]), remaining, k)
        yield trace.logits[pos], remaining, accepted, observed
        pos += accepted + 1


def logistic_objective(params, x, y):
    linear = x @ params
    loss = np.logaddexp(0, linear) - y * linear
    gradient = x.T @ (expit(linear) - y) / len(y)
    return loss.mean(), gradient


def calibrate(traces):
    """Use successes and the first observed rejection for each conditional hazard."""
    logits, labels = defaultdict(list), defaultdict(list)
    for trace in traces:
        for scores, _, accepted, observed in fixed_steps(trace, DEPTH):
            for d in range(observed):
                logits[d].append(scores[d])
                labels[d].append(d < accepted)
    fits = []
    for d in range(DEPTH):
        x = np.column_stack([np.ones(len(logits[d])), logits[d]])
        y = np.asarray(labels[d])
        if not (0 < y.sum() < len(y)):
            raise ValueError(f"missing conditional outcome at depth {d + 1}")

        result = minimize(
            logistic_objective,
            (0.0, 1.0),
            args=(x, y),
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None), (0.0, None)],
            options={"gtol": 1e-9, "ftol": 1e-12},
        )
        if not result.success:
            raise RuntimeError(result.message)
        fits.append(
            {
                "depth": d + 1,
                "fit_labels": len(y),
                "fit_positive": int(y.sum()),
                "intercept": float(result.x[0]),
                "slope": float(result.x[1]),
            }
        )
    return fits


def full_width(traces, k):
    logits, y, labels = [], [], []
    short = Counter()
    for trace in traces:
        for scores, remaining, accepted, _ in fixed_steps(trace, k):
            if remaining < k:
                short[trace.workload] += 1
            else:
                logits.append(scores[:k])
                y.append(accepted)
                labels.append(trace.workload)
    return np.asarray(logits), np.asarray(y), np.asarray(labels), short


def empirical_survival(y, k):
    pmf = np.bincount(y, minlength=k + 1) / len(y)
    return pmf[::-1].cumsum()[-2::-1]


def score(survival, y):
    k = survival.shape[1]
    thresholds = np.arange(1, k + 1)
    observed = y[:, None] >= thresholds
    pmf = -np.diff(np.pad(survival, ((0, 0), (1, 1)), constant_values=(1, 0)), axis=1)
    median = (survival > 0.5).sum(axis=1)
    mode = pmf.argmax(axis=1)
    bins = np.minimum((survival * 10).astype(int), 9)
    reliability = []
    for idx, depth in enumerate(thresholds):
        by_bin = []
        for b in range(10):
            mask = bins[:, idx] == b
            if mask.any():
                by_bin.append(
                    {
                        "bin": b,
                        "steps": int(mask.sum()),
                        "predicted": float(survival[mask, idx].mean()),
                        "observed": float(observed[mask, idx].mean()),
                    }
                )
        reliability.append(
            {
                "depth": int(depth),
                "predicted": float(survival[:, idx].mean()),
                "observed": float(observed[:, idx].mean()),
                "ece": sum(b["steps"] * abs(b["predicted"] - b["observed"]) for b in by_bin)
                / len(y),
                "bins": by_bin,
            }
        )
    return {
        "mae_median": float(np.abs(y - median).mean()),
        "exact_accuracy_mode": float((y == mode).mean()),
        "mean_true_count": float(y.mean()),
        "mean_expected_count": float(survival.sum(axis=1).mean()),
        "ranked_probability_score": float(np.square(survival - observed).mean()),
        "mean_threshold_ece": float(np.mean([r["ece"] for r in reliability])),
        "threshold_reliability": reliability,
    }


def evaluate(train, test, intercept, slope):
    rows = []
    for k in BUDGETS:
        _, fit_y, fit_labels, _ = full_width(train, k)
        test_logits, test_y, test_labels, short = full_width(test, k)
        priors = {w: empirical_survival(fit_y[fit_labels == w], k) for w in SLICES}
        for workload in ("mixed", *SLICES):
            workloads = SLICES if workload == "mixed" else (workload,)
            mask = np.isin(test_labels, workloads)
            logits, y, labels = test_logits[mask], test_y[mask], test_labels[mask]
            pooled_prior = np.broadcast_to(empirical_survival(fit_y, k), logits.shape)
            workload_prior = np.stack([priors[label] for label in labels])
            surv = {
                "pooled_prior": pooled_prior,
                "workload_prior": workload_prior,
                "native": expit(logits).cumprod(axis=1),
                "calibrated": expit(logits * slope[:k] + intercept[:k]).cumprod(axis=1),
            }
            rows.append(
                {
                    "workload": workload,
                    "k": k,
                    "fit_prompts": sum(t.workload in workloads for t in train),
                    "test_prompts": sum(t.workload in workloads for t in test),
                    "test_full_width_steps": len(y),
                    "test_full_width_steps_by_workload": dict(Counter(labels.tolist())),
                    "test_short_steps_excluded_by_workload": {w: short[w] for w in workloads},
                    "accepted_count_histogram": np.bincount(y, minlength=k + 1).tolist(),
                    "metrics": {name: score(survival, y) for name, survival in surv.items()},
                }
            )
    return rows


def check_split(traces, validation, frozen, cases):
    train_keys, test_keys = frozen["fit_prompts"], frozen["test_prompts"]
    if (
        validation != frozen["validation"]
        or validation["prefix_disagreements"] != 0
        or len(set(train_keys + test_keys)) != 64
        or set(traces) != set(train_keys + test_keys)
    ):
        raise ValueError("frozen split or capture attribution differs")
    train, test = ([traces[key] for key in keys] for keys in (train_keys, test_keys))
    for group in (train, test):
        if Counter(t.workload for t in group) != dict.fromkeys(SLICES, 16):
            raise ValueError("expected 16 prompts per workload in each split")
        for t in group:
            if len(t.prefix) + 1 != cases[t.key][0]:
                raise ValueError("native and plain captures have different lengths")
    train_prompt_hashes = {cases[t.key][2] for t in train}
    test_prompt_hashes = {cases[t.key][2] for t in test}
    if train_prompt_hashes & test_prompt_hashes:
        raise ValueError("prompt token hash is shared across fit and holdout")
    return train, test


def policy(test, frozen, intercept, slope):
    calibrated = [replace(t, logits=t.logits * slope + intercept) for t in test]
    rows = []
    for budget in (3, 5):
        arms = {
            "uniform": replay(test, 16, budget, "uniform", None),
            "native": replay(test, 16, budget, "confidence", None),
            "calibrated": replay(calibrated, 16, budget, "confidence", None),
        }
        if budget == 3:
            archived = next(
                c["arms"]
                for c in frozen["cells"]
                if (c["workload"], c["concurrency"], c["budget"]) == ("mixed", 16, 3)
            )
            if arms["uniform"] != archived["uniform"] or arms["native"] != archived["confidence"]:
                raise ValueError("previously archived replay results differ")
        rows.append({"budget": budget, "concurrency": 16, "arms": arms})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--target-contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frozen = json.loads((args.native / "comparison.json").read_text())
    traces, validation = load(args.native)
    contract = json.loads(args.target_contract.read_text())
    eos_ids = set(contract["target"]["tokens"]["generation_eos_token_id"])
    cases = greedy_cases(args.captures, eos_ids)
    train, test = check_split(traces, validation, frozen, cases)
    fit = calibrate(train)
    intercept = np.array([f["intercept"] for f in fit])
    slope = np.array([f["slope"] for f in fit])
    output = {
        "capture_validation": validation,
        "split": "original frozen 4107305-era split, token hash disjoint",
        "fit_prompts": len(train),
        "test_prompts": len(test),
        "conditional_calibration_fit": fit,
        "fixed_k_count_prediction": evaluate(train, test, intercept, slope),
        "mixed_queue_equal_budget_replay": policy(test, frozen, intercept, slope),
    }
    write_json(args.output, output)


if __name__ == "__main__":
    main()
