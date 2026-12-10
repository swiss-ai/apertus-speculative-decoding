"""Evaluate frozen predictors on a named split and emit shareable prompt-paired summaries."""

import argparse
import hashlib
import json
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
from budget_sweep import request_batches, sweep_allocations
from length_metrics import DEPTH, prediction_rows, smallest_matching_budget, summarize

WORKLOADS = ("math-gsm8k", "probe-humaneval")
MODELS = ("4b", "8b")
LEARNED = ("dscale", "dscale_stats", "gru", "gru_stats")
METHODS = ("archived_dscale", "empirical", "calibrated_confidence", "dcut", *LEARNED)
COMPARISONS = [
    *((m, "dcut") for m in METHODS if m != "dcut"),
    ("dscale_stats", "dscale"),
    ("gru", "dscale"),
    ("gru_stats", "gru"),
    ("gru_stats", "dscale_stats"),
]


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_streams(root, workload, keys):
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate prompt in manifest")
    from fit_study import load_streams as load_fit_streams

    streams, _ = load_fit_streams(root / workload, keys)
    return {k: (s.features, s.labels, s.offsets, s.hf_stable) for k, s in streams.items()}


def filtered(traces, stable_only):
    return {
        k: tuple(a[stable] if stable_only else a for a in (x, y, offsets))
        for k, (x, y, offsets, stable) in traces.items()
    }


def dcut_utilities(log_reach):
    # Predicted progress for each budget in this cohort under confidence ranking.
    n = len(log_reach)
    ranked = np.sort(log_reach.ravel())[::-1].astype(np.float64)
    return (n + np.r_[0.0, np.cumsum(np.exp(ranked))][n * np.arange(DEPTH + 1)]).tolist()


def evaluate_workload(streams, scorer, decision, cohort_output):
    from predictor_study import dcut_log_reach

    lengths = {k: len(v[1]) for k, v in streams.items()}
    prompt_rows = {}

    # Individual predictors use only the request features, offset and cohort live count.
    # Compute a full stream for each live count it encounters during the rebuilt jackknives.
    @cache
    def predictions(key, live):
        x, _, offsets = streams[key]
        return scorer.score(x, offsets, live)

    @cache
    def confidence(key):
        return dcut_log_reach(streams[key][0])

    def cohort_inputs(batch, methods):
        labels = np.array([streams[k][1][i] for k, i in batch])
        log_reach = np.stack([confidence(k)[i] for k, i in batch])
        cached = [(predictions(k, len(batch)), i) for k, i in batch]
        scores = {
            name: np.stack([p[name][i] for p, i in cached])
            for name in (methods if methods is not None else cached[0][0])
        }
        return labels, log_reach, scores

    for batch in request_batches(lengths):
        y, log_reach, scores = cohort_inputs(batch, None)
        ranking = {k: v for k, v in scores.items() if k != "dcut"}
        kept = sweep_allocations(y, ranking, log_reach)
        truth = np.arange(DEPTH) < y[:, None]
        rows = prediction_rows({**scores, "oracle": truth}, y)
        rows.update({f"{k}/kept": v for k, v in kept.items()})
        for i, (key, _) in enumerate(batch):
            if key not in prompt_rows:
                prompt_rows[key] = {k: np.array(v[i], dtype=np.float64) for k, v in rows.items()}
            else:
                for k, v in rows.items():
                    prompt_rows[key][k] += v[i]
        cohort = {
            "live": len(batch),
            "dcut_expected_committed": dcut_utilities(log_reach),
            "accepted": {k: a.sum(0).tolist() for k, a in kept.items() if "_seed_" not in k},
        }
        cohort_output.write(json.dumps(cohort, allow_nan=False) + "\n")

    if decision is None:
        return prompt_rows, []

    # Shared cohorts recur when different prompts are omitted. Each cache entry
    # contains new predictions for the live count of that exact ordered cohort.
    @lru_cache(maxsize=32768)
    def main_totals(batch):
        y, log_reach, scores = cohort_inputs(batch, METHODS)
        ranking = {k: v for k, v in scores.items() if k != "dcut"}
        kept = sweep_allocations(y, ranking, log_reach)
        stats = prediction_rows(scores, y)
        return {
            "steps": np.array(len(y)),
            **{f"{k}/kept": v.sum(0) for k, v in kept.items()},
            **{k: v.sum() for k, v in stats.items() if k.endswith(("/exact", "/mae"))},
        }

    omissions = []
    for omit in sorted(prompt_rows):
        totals = {}
        for batch in request_batches(lengths, omit=omit):
            for k, v in main_totals(batch).items():
                totals[k] = totals.get(k, 0) + v
        omissions.append(totals)
    return prompt_rows, omissions


def add_jackknife(result, prompts, omissions, decision):
    candidate, budget = decision
    for scope in (*WORKLOADS, "pooled"):
        group = WORKLOADS if scope == "pooled" else [scope]
        values = {}
        for w in group:
            unchanged = [
                stats
                for (workload, _), stats in prompts.items()
                if workload in group and workload != w
            ]
            for omit in omissions[w]:
                if not omit:
                    continue
                totals = {k: a + sum(row[k] for row in unchanged) for k, a in omit.items()}
                n = totals["steps"]
                ref = totals["dcut/kept"][7]
                comparisons = {}
                for key, kept in totals.items():
                    if key.endswith("/kept"):
                        name = key.split("/")[0]
                        comparisons[f"{name}/gain_at_eight"] = (kept[7] + n) / (ref + n) - 1
                        comparisons[f"{name}/matching_budget"] = smallest_matching_budget(kept, ref)
                comparisons["selected/gain_at_frozen_budget"] = (
                    totals[f"{candidate}/kept"][budget - 1] + n
                ) / (ref + n) - 1
                for method, control in COMPARISONS:
                    for metric in ("exact", "mae"):
                        comparisons[f"{method} minus {control}/{metric}"] = (
                            totals[f"{method}/{metric}"] - totals[f"{control}/{metric}"]
                        ) / n
                for k, v in comparisons.items():
                    values.setdefault(k, []).append(v)
        if values:
            result[scope]["rebuilt_leave_one_out"] = {
                "omissions": len(next(iter(values.values()))),
                "ranges": {k: [float(min(a)), float(max(a))] for k, a in values.items()},
            }


def evaluate(args):
    import torch
    from predictor_study import StudyScorer

    torch.set_num_threads(2)
    freeze = read_json(args.freeze)
    if freeze["evaluation"] != args.split or set(freeze["models"]) != set(MODELS):
        raise ValueError("expected selections locked for both targets and this evaluation split")
    fresh = args.split == "confirmation"
    manifest = read_json(args.manifest) if fresh else None
    if fresh and sha256(args.manifest) != freeze["split_manifest_sha256"]:
        raise ValueError("confirmation manifest changed after freeze")
    args.output.mkdir(parents=True, exist_ok=False)
    for model in MODELS:
        record = freeze["models"][model]
        if sha256(Path(record["fit_summary"])) != record["fit_summary_sha256"]:
            raise ValueError("training selection receipt changed")
        model_dir = Path(record["checkpoint_directory"])
        for relative, expected in record["checkpoint_sha256"].items():
            if sha256(model_dir.parent / relative) != expected:
                raise ValueError("frozen checkpoints changed")
        scorer = StudyScorer.load(model_dir)
        decision = (record["candidate"], record["matching_budget"])
        if decision[0] not in METHODS or not 1 <= decision[1] <= 16:
            raise ValueError("invalid development choice")
        root = args.traces / model
        if fresh:
            groups = manifest["splits"]["confirmation"][model]
        else:
            groups = {w: g["test"] for w, g in read_json(root / "prompt-split.json").items()}
        expected = 48 if fresh else 16
        if any(len(groups[w]) != expected for w in WORKLOADS):
            raise ValueError("incomplete split")
        traces = {w: load_streams(root, w, groups[w]) for w in WORKLOADS}
        reports = {}
        for name in ("all", "reference_stable"):
            prompts, omissions = {}, {}
            for w, data in traces.items():
                with (args.output / f"{model}-{name}-{w}-cohorts.jsonl").open("x") as out:
                    rows, omissions[w] = evaluate_workload(
                        filtered(data, name == "reference_stable"), scorer, decision, out
                    )
                prompts.update({(w, key): row for key, row in rows.items()})
            report = {}
            for scope in (*WORKLOADS, "pooled"):
                selected = {k: v for k, v in prompts.items() if scope == "pooled" or k[0] == scope}
                report[scope] = summarize(selected, COMPARISONS, decision)
            add_jackknife(report, prompts, omissions, decision)
            reports[name] = report
        write_json(args.output / f"{model}.json", reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["archive", "confirmation"])
    p.add_argument("traces", type=Path, help="split root containing 4b and 8b")
    p.add_argument("freeze", type=Path)
    p.add_argument("output", type=Path, help="new protected result directory")
    p.add_argument("--manifest", type=Path)
    args = p.parse_args()
    if args.split == "confirmation" and args.manifest is None:
        p.error("a frozen fresh split manifest is required for confirmation")
    evaluate(args)
