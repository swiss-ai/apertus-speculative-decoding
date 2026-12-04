"""Compare equal-budget greedy verifiers on disjoint prompts, without serving an engine."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEPTH = 7
SLICES = ("chat", "code-multi")
DECAY = 0.8
PRIOR_WEIGHT = 4.0


@dataclass
class Trace:
    key: str
    workload: str
    logits: np.ndarray
    prefix: np.ndarray


def load(root):
    traces = {}
    errors = 0
    for shard in range(4):
        with np.load(root / f"shard-{shard}.npz", allow_pickle=False) as data:
            for field in sorted(data.files):
                if not field.endswith("_workload"):
                    continue
                key = field.split("_")[0]
                logits = data[f"{key}_confidence"].astype(np.float64)
                prefix = data[f"{key}_prefix"]
                remaining = np.arange(len(prefix), 0, -1)
                if (
                    key in traces
                    or logits.shape != (len(prefix), DEPTH)
                    or not len(prefix)
                    or not np.isfinite(logits).all()
                    or (prefix < 0).any()
                    or (prefix > np.minimum(DEPTH, remaining)).any()
                ):
                    raise ValueError(f"invalid trace {key}")
                errors += int(data[f"{key}_disagreements"])
                traces[key] = Trace(key, str(data[field]), logits, prefix)
    if Counter(t.workload for t in traces.values()) != dict.fromkeys(SLICES, 32):
        raise ValueError("expected 32 distinct prompts from each slice")
    anchors = sum(len(t.prefix) for t in traces.values())
    if errors > 0.01 * anchors:
        raise ValueError(f"capture disagrees at {errors}/{anchors} anchors")
    return traces, {"anchors": anchors, "prefix_disagreements": errors}


def exposure(prefix, remaining, allocated):
    """Only the survived prefix and at most one real rejection supply labels."""
    accepted = min(prefix, allocated)
    observed = accepted + int(accepted < min(allocated, remaining))
    return accepted, observed


def history_prior(train):
    successes = np.ones(DEPTH)
    trials = np.full(DEPTH, 2.0)
    for t in train:
        remaining = np.arange(len(t.prefix), 0, -1)
        depth = np.arange(DEPTH)
        trials += ((remaining[:, None] > depth) & (t.prefix[:, None] >= depth)).sum(0)
        successes += (t.prefix[:, None] > depth).sum(0)
    return np.log(successes / (trials - successes))


def allocate(logits, budget):
    """Stable prefix order resolves ties. Each live request also gets one target slot."""
    log_survival = np.cumsum(-np.logaddexp(0, -logits), axis=1)
    selected = np.argsort(-log_survival.ravel(), kind="stable")[: len(logits) * budget]
    return np.bincount(selected // DEPTH, minlength=len(logits))


def replay(queue, concurrency, budget, arm, prior, strength=1.0):
    # One row per unique request. A queued request enters with empty history.
    active = list(range(min(concurrency, len(queue))))
    next_request = len(active)
    anchor = np.zeros(len(queue), dtype=int)
    observed = np.zeros(len(queue))
    expected = np.zeros(len(queue))
    trials = np.zeros(len(queue))
    steps = work = slots = 0
    while active:
        current = np.stack([queue[i].logits[anchor[i]] for i in active])
        if arm == "history":
            current = np.broadcast_to(prior, current.shape)
        # Compare odds after shrinking observed success and expected success toward
        # the same prior. On a cold request the log-odds correction is exactly zero.
        a, e, n = observed[active], expected[active], trials[active]
        mass = PRIOR_WEIGHT / 2
        shift = np.log((a + mass) / (n - a + mass)) - np.log((e + mass) / (n - e + mass))
        scores = current + strength * shift[:, None] if arm in ("history", "combined") else current
        chosen = np.full(len(active), budget) if arm == "uniform" else allocate(scores, budget)
        work += len(active)
        steps += 1
        slots += int(chosen.sum())
        survivors = []
        for row, i in enumerate(active):
            t = queue[i]
            pos = anchor[i]
            remaining = len(t.prefix) - pos
            accepted, known = exposure(int(t.prefix[pos]), remaining, int(chosen[row]))
            if arm in ("history", "combined"):
                observed[i] = DECAY * observed[i] + accepted
                expected[i] = (
                    DECAY * expected[i] + np.exp(-np.logaddexp(0, -current[row, :known])).sum()
                )
                trials[i] = DECAY * trials[i] + known
            anchor[i] += min(remaining, accepted + 1)
            if anchor[i] < len(t.prefix):
                survivors.append(i)
            elif next_request < len(queue):
                survivors.append(next_request)
                next_request += 1
        active = survivors
    if slots != budget * work:
        raise ValueError("allocated budget differs from the comparator")
    return {
        "request_steps": work,
        "steps": steps,
        "draft_slots": slots,
        "tokens": int(anchor.sum()),
        "tokens_per_request_step": float(anchor.sum() / work),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data, validation = load(args.capture)
    train, test = [], []
    for name in SLICES:
        ordered = sorted((t for t in data.values() if t.workload == name), key=lambda t: t.key)
        train.extend(ordered[::2])
        test.extend(ordered[1::2])
    rng = np.random.default_rng(20261204)
    rng.shuffle(train)
    rng.shuffle(test)
    prior = history_prior(train)
    # First maximum wins, including zero feedback if it ties on calibration prompts.
    gains = (0.0, 0.5, 1.0, 2.0)
    fit = [replay(train, 16, 3, "combined", prior, g)["request_steps"] for g in gains]
    strength = gains[int(np.argmin(fit))]
    cells = []
    for name in ("mixed", *SLICES):
        q = [t for t in test if name == "mixed" or t.workload == name]
        for concurrency in (8, 16, 32):
            if concurrency > len(q):
                continue
            for budget in (2, 3, 4):
                arms = {
                    arm: replay(
                        q, concurrency, budget, arm, prior, strength if arm == "combined" else 1.0
                    )
                    for arm in ("uniform", "confidence", "history", "combined")
                }
                cells.append(
                    {"workload": name, "concurrency": concurrency, "budget": budget, "arms": arms}
                )
    out = {
        "validation": validation,
        "fit_prompts": [t.key for t in train],
        "test_prompts": [t.key for t in test],
        "fit_strengths": gains,
        "fit_request_steps": fit,
        "selected_strength": strength,
        "prior_logits": prior.tolist(),
        "cells": cells,
    }
    with args.output.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
