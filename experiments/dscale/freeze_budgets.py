"""Freeze the candidate and operating budget for both targets using development folds only."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from length_report import (
    METHODS,
    MODELS,
    WORKLOADS,
    evaluate_workload,
    filtered,
    load_streams,
    read_json,
    sha256,
    smallest_matching_budget,
    write_json,
)
from predictor_study import StudyScorer


def freeze_model(args, model, manifest):
    fit = (args.fits / model).resolve()
    summary = read_json(fit / "summary.json")
    exploratory = args.evaluation == "archive"
    if summary["mode"] != ("exploratory" if exploratory else "independent"):
        raise ValueError("fit does not correspond to evaluation split")
    root = args.development / model
    folds = read_json(fit / "folds.json")
    if exploratory:
        expected = {w: r["train"] for w, r in read_json(root / "prompt-split.json").items()}
    else:
        expected = manifest["splits"]["development"][model]
    if len(folds) != 4 or any(
        sorted(key for fold in folds for key in fold[w]) != sorted(expected[w]) for w in WORKLOADS
    ):
        raise ValueError("OOF membership does not match development split")
    checksums = summary["checkpoint_hashes"]
    for name, checksum in checksums.items():
        if sha256(fit / name) != checksum:
            raise ValueError("checkpoint digest mismatch")

    selected = summary["selected"]
    eligible = set(METHODS) - ({"archived_dscale"} if exploratory else set())
    brier = summary["oof"]["all"]["pooled"]["methods"]
    if set(summary["eligible"]) != eligible or selected != min(
        eligible, key=lambda name: (brier[name]["brier"], name)
    ):
        raise ValueError("predictor selection differs from protocol")
    kept = np.zeros(16, dtype=np.int64)
    reference = 0
    with ExitStack() as stack:
        outputs = {
            (subset, w): stack.enter_context(
                (args.output / f"{model}-{subset}-{w}-cohorts.jsonl").open("x")
            )
            for subset in ("all", "reference_stable")
            for w in WORKLOADS
        }
        for fold, groups in enumerate(folds):
            scorer = StudyScorer.load(fit / f"fold_{fold}", include_archived=not exploratory)
            for w in WORKLOADS:
                traces = load_streams(root, w, groups[w])
                for subset in ("all", "reference_stable"):
                    rows, _ = evaluate_workload(
                        filtered(traces, subset == "reference_stable"),
                        scorer,
                        None,
                        outputs[subset, w],
                    )
                    if subset == "all":
                        for row in rows.values():
                            kept += row[f"{selected}/kept"].astype(np.int64)
                            reference += int(row["dcut/kept"][7])
    budget = smallest_matching_budget(kept, reference)
    if budget is None:
        raise ValueError("full-width endpoint cannot fall below D-cut at eight")
    return {
        "candidate": selected,
        "matching_budget": budget,
        "oof_brier": {name: brier[name]["brier"] for name in sorted(eligible)},
        "oof_kept_by_budget": kept.tolist(),
        "oof_dcut_kept_at_eight": reference,
        "folds_sha256": sha256(fit / "folds.json"),
        "fit_summary": str(fit / "summary.json"),
        "fit_summary_sha256": sha256(fit / "summary.json"),
        "checkpoint_directory": str(fit / "final"),
        "checkpoint_sha256": {
            name: value
            for name, value in checksums.items()
            if name.startswith("final/") or name == "archived.pt"
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evaluation", choices=["archive", "confirmation"])
    p.add_argument("development", type=Path)
    p.add_argument("fits", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--manifest", type=Path)
    args = p.parse_args()
    manifest = None
    if args.evaluation == "confirmation":
        if args.manifest is None:
            p.error("fresh evaluation needs the frozen task manifest")
        manifest = read_json(args.manifest)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "evaluation": args.evaluation,
        "split_manifest_sha256": sha256(args.manifest) if manifest else None,
        "models": {m: freeze_model(args, m, manifest) for m in MODELS},
    }
    write_json(args.output / "freeze.json", receipt)


if __name__ == "__main__":
    main()
