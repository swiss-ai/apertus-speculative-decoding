"""Compare observed progress with full-width replay on the same development prompts."""

import argparse
import json
from pathlib import Path

import numpy as np
from budget_sweep import evaluate_cohorts
from engine_probe import digest, visible_tokens
from engine_profile import sha256
from serving_gate import jsonl


def replay_progress(path, horizons, scorer, candidate, verify):
    from predictor_study import dcut_log_reach

    streams = {}
    for key, horizon in horizons.items():
        file = path / f"trace-{key}.npz"
        verify(file)
        with np.load(file) as row:
            offsets = row["offsets"]
            mask = offsets + 1 < horizon
            clipped = np.minimum(row["labels"][mask], horizon - 2 - offsets[mask])
            streams[key] = row["features"][mask], clipped, offsets[mask]

    def score(requests, live):
        feats, counts, offsets = zip(
            *(tuple(column[pos] for column in streams[key]) for key, pos in requests), strict=True
        )
        features = np.stack(feats)
        learned = {}
        if candidate != "dcut":
            learned[candidate] = scorer.score(features, np.asarray(offsets), live)[candidate]
        return np.asarray(counts), learned, dcut_log_reach(features)

    sums, steps = {}, 0
    live_count = len(horizons)
    lengths = {key: len(columns[1]) for key, columns in streams.items()}
    for requests, _, allocated in evaluate_cohorts(lengths, score, concurrency=live_count):
        if len(requests) != live_count:
            break
        steps += len(requests)
        for policy, counts in allocated.items():
            if policy not in sums:
                sums[policy] = np.zeros(counts.shape[1], dtype=np.int64)
            sums[policy] += len(requests) + counts.sum(0)
    return steps, sums


def capped_completion(case, horizon, eos_ids, ignores_eos):
    tokens = case["token_ids"]
    if not ignores_eos and case["finish_reason"] == "stop" and len(tokens) <= horizon:
        reason = "stop"
    elif len(tokens) >= horizon:
        reason = "length"
    else:
        return None
    return digest(visible_tokens(tokens[:horizon], eos_ids)), reason


def fit_receipt(fit, frozen, candidate):
    expected = {
        "folds.json": frozen["folds_sha256"],
        "summary.json": frozen["fit_summary_sha256"],
        **frozen["checkpoint_sha256"],
    }
    verified = {}
    for name, expected_sha in expected.items():
        if name == "archived.pt" and candidate != "archived_dscale":
            continue
        path = fit / name.removeprefix("final/") if name.startswith("final/") else fit.parent / name
        actual = sha256(path)
        if actual != expected_sha:
            raise ValueError(f"replay diagnostic fit differs from frozen {name}")
        verified[name] = actual
    return {
        "fit_directory": str(fit),
        "frozen_checkpoint_directory": frozen["checkpoint_directory"],
        "verified_hashes": verified,
    }


def measure(args):
    from predictor_study import StudyScorer

    config_file = args.profile / "metadata.json"
    config = json.loads(config_file.read_text())
    candidate = config["candidate"] or "dcut"
    freeze = json.loads(args.study_freeze.read_text())
    selected = freeze["models"][args.model]
    if freeze["evaluation"] != "confirmation" or selected["candidate"] != candidate:
        raise ValueError("replay diagnostic must use the frozen fresh development winner")
    fit = fit_receipt(args.fit, selected, candidate)
    scorer = (
        StudyScorer.load(args.fit, include_archived=candidate == "archived_dscale")
        if candidate != "dcut"
        else None
    )
    manifest = {
        filename.removeprefix("./"): checksum
        for checksum, filename in (
            line.split("  ", 1) for line in args.development_manifest.read_text().splitlines()
        )
    }
    certified = {}

    def verify(path):
        key = f"{args.model}/{path.relative_to(args.development_references)}"
        if key not in certified:
            actual = sha256(path)
            if manifest.get(key) != actual:
                raise ValueError(f"uncertified development replay artifact {key}")
            certified[key] = actual

    horizon = config["profile_tokens"]
    ignores_eos = config["ignore_eos"]
    eos_ids = config["eos_token_ids"]
    cached, trajectories = {}, {}
    costs = args.profile / "costs.jsonl"
    records = []
    for row in jsonl(costs):
        if row["policy"] not in {"uniform", "dcut", candidate}:
            continue
        workload = row["workload"]
        keys = tuple(row["prompt_sha256"])
        group = workload, keys
        if workload not in trajectories:
            source = args.development_references / f"{workload}-reference.json"
            verify(source)
            cases = json.loads(source.read_text())["cases"]
            trajectories[workload] = {item["prompt_ids_sha256"]: item for item in cases}
        expected = [trajectories[workload][key] for key in keys]
        capped = [capped_completion(case, horizon, eos_ids, ignores_eos) for case in expected]
        comparable = sum(result is not None for result in capped)
        exact = sum(
            result == (observed, finish)
            for result, observed, finish in zip(
                capped, row["visible_token_sha256"], row["finish_reasons"], strict=True
            )
        )
        if group not in cached:
            horizons = {
                key: min(horizon, len(case["token_ids"]))
                for key, case in zip(keys, expected, strict=True)
            }
            cached[group] = replay_progress(
                args.development_references / workload, horizons, scorer, candidate, verify
            )
        steps, progress = cached[group]
        actual = row["committed_per_request_step"]
        replay = int(progress[row["policy"]][row["width"] - 1]) / steps if steps else None
        admission_matches = list(keys) == sorted(keys)
        reasons = []
        if exact != len(keys):
            reasons.append("capped_greedy_or_termination_difference")
        if not admission_matches:
            reasons.append("admission_order_difference")
        if replay is None:
            reasons.append("no_complete_live_replay_cohort")
        records.append(
            {
                **{key: row[key] for key in ("workload", "live", "policy", "width", "repeat")},
                "comparable_prompts": comparable,
                "matching_early_greedy_prompts": exact,
                "admission_order_matches_replay": admission_matches,
                "live_steps": row["steps"],
                "replay_request_steps": steps,
                "observed_committed_per_request_step": actual,
                "replay_committed_per_request_step": replay,
                "missing_factor_reasons": reasons,
                "observed_over_replay": actual / replay if not reasons else None,
            }
        )
    return {
        "profile_sha256": sha256(costs),
        "profile_config_sha256": sha256(config_file),
        "study_freeze_sha256": sha256(args.study_freeze),
        "development_manifest_sha256": sha256(args.development_manifest),
        "development_references": str(args.development_references),
        "certified_development_files": certified,
        "fit": fit,
        "scope": "first generated segment of matched development prompts with full live cohorts",
        "metrics": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("development_references", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=("4b", "8b"), required=True)
    parser.add_argument("--study-freeze", type=Path, required=True)
    parser.add_argument("--development-manifest", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x") as file:
        json.dump(measure(args), file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
