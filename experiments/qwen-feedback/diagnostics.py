"""Retrospective checks on the frozen holdout, using the original replay and split."""

import argparse
import json
from pathlib import Path

import numpy as np
from replay import DECAY, PRIOR_WEIGHT, exposure, load, replay


def calibration(queue, strengths, budget):
    """Compare probabilities on identical observed positions of a fixed-length verifier."""
    loss = np.zeros(len(strengths))
    brier = np.zeros(len(strengths))
    labels = 0
    for trace in queue:
        pos = 0
        actual = expected = trials = 0.0
        while pos < len(trace.prefix):
            half = PRIOR_WEIGHT / 2
            shift = np.log((actual + half) / (trials - actual + half)) - np.log(
                (expected + half) / (trials - expected + half)
            )
            remaining = len(trace.prefix) - pos
            accepted, known = exposure(int(trace.prefix[pos]), remaining, budget)
            logits = trace.logits[pos, :known]
            scores = logits + np.asarray(strengths)[:, None] * shift
            observed = np.arange(known) < accepted
            loss += np.logaddexp(0, np.where(observed, -scores, scores)).sum(axis=1)
            predicted = np.exp(-np.logaddexp(0, -scores))
            brier += np.square(predicted - observed).sum(axis=1)
            labels += known
            actual = DECAY * actual + accepted
            expected = DECAY * expected + np.exp(-np.logaddexp(0, -logits)).sum()
            trials = DECAY * trials + known
            pos += min(remaining, accepted + 1)
    return {
        "exposed_labels": labels,
        "binary_log_loss": (loss / labels).tolist(),
        "brier": (brier / labels).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frozen = json.loads((args.capture / "comparison.json").read_text())
    traces, validation = load(args.capture)
    test_ids = frozen["test_prompts"]
    if (
        validation != frozen["validation"]
        or len(set(test_ids)) != 32
        or set(test_ids).intersection(frozen["fit_prompts"])
    ):
        raise ValueError("unexpected holdout or source capture")
    queue = [traces[key] for key in test_ids]
    strengths = frozen["fit_strengths"]
    prior = np.asarray(frozen["prior_logits"])
    outcomes = [replay(queue, 16, 3, "combined", prior, value) for value in strengths]
    primary = next(
        cell["arms"]
        for cell in frozen["cells"]
        if (cell["workload"], cell["concurrency"], cell["budget"]) == ("mixed", 16, 3)
    )
    if outcomes[strengths.index(0.0)] != primary["confidence"]:
        raise ValueError("holdout baseline differs from the original replay")
    summary = {
        "strengths": strengths,
        "mixed_c16_budget3": outcomes,
        "common_fixed_k3_calibration": calibration(queue, strengths, 3),
    }
    with args.output.open("x") as out:
        json.dump(summary, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
