"""Fit and freeze either the archived-replay or independent DScale predictor comparison."""

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from dvl import DEPTH
from fit import WORKLOADS, cohorts
from predictor_study import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    RAW_FEATURES,
    SEEDS,
    VARIANTS,
    StudyScorer,
    dcut_log_reach,
    depth_rows,
    fit_confidence,
    fit_model,
)

FOLDS = 4
FOLD_SEED = 20261204
CONCURRENCY = 8


@dataclass
class Stream:
    features: np.ndarray
    labels: np.ndarray
    offsets: np.ndarray
    hf_stable: np.ndarray


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def load_streams(path, keys):
    streams = {}
    hashes = {}
    for key in sorted(keys):
        if len(key) != 64 or set(key) - set("0123456789abcdef"):
            raise ValueError(f"invalid prompt digest {key!r}")
        file = path / f"trace-{key}.npz"
        with np.load(file) as capture:
            x, y, offsets, stable = (
                capture[name] for name in ("features", "labels", "offsets", "hf_stable")
            )
        if (
            x.shape != (len(y), RAW_FEATURES)
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            or y.shape != (len(y),)
            or y.dtype.kind not in "iu"
            or (y < 0).any()
            or (y > DEPTH).any()
            or offsets.shape != y.shape
            or offsets.dtype.kind not in "iu"
            or stable.shape != y.shape
            or stable.dtype != bool
            or (len(y) and (offsets[0] != 0 or not np.array_equal(np.diff(offsets), 1 + y[:-1])))
        ):
            raise ValueError(f"invalid full-width trajectory {file}")
        streams[key] = Stream(x, y, offsets, stable)
        hashes[str(file)] = sha256(file)
    return streams, hashes


def rows(groups):
    output = {key: [] for key in ("features", "labels", "offsets", "hf_stable")}
    workload_ids, prompt_ids, live_counts = [], [], []
    for workload in WORKLOADS:
        streams = groups[workload]
        for batch in cohorts(
            {key: (stream.features, stream.labels) for key, stream in streams.items()},
            concurrency=CONCURRENCY,
        ):
            for key, row in batch:
                stream = streams[key]
                for name, values in output.items():
                    values.append(getattr(stream, name)[row])
                workload_ids.append(workload)
                prompt_ids.append(key)
                live_counts.append(len(batch))
    if not prompt_ids:
        raise ValueError("group has no eligible request-steps")
    return {
        **{name: np.asarray(values) for name, values in output.items()},
        "workload": np.asarray(workload_ids),
        "prompt": np.asarray(prompt_ids),
        "live": np.asarray(live_counts),
    }


def fold_keys(groups):
    def rank(workload, key):
        return hashlib.sha256(f"{FOLD_SEED}/{workload}/{key}".encode()).digest()

    assignment = []
    for fold in range(FOLDS):
        assignment.append(
            {
                workload: sorted(keys, key=lambda key: rank(workload, key))[fold::FOLDS]
                for workload, keys in groups.items()
            }
        )
    return assignment


def fit_group(path, data):
    path.mkdir()
    x, y = data["features"], data["labels"]
    truth = np.arange(1, DEPTH + 1) <= y[:, None]
    logs, values = fit_confidence(dcut_log_reach(x), truth)
    np.savez_compressed(
        path / "baselines.npz",
        empirical=truth.mean(axis=0),
        calibration_logs=logs,
        calibration_values=values,
    )
    history = {}
    for variant in VARIANTS:
        input_rows = depth_rows(x, data["offsets"], data["live"], variant)
        for seed in SEEDS:
            name = f"{variant}_seed_{seed}"
            fitted, history[name] = fit_model(input_rows, torch.from_numpy(y).long(), variant, seed)
            torch.save(fitted, path / f"{name}.pt")
    write_json(path / "history.json", history)
    print(f"{path.name} frozen from {len(y)} fit request-steps", flush=True)
    return len(y)


def score_rows(path, data, include_archived):
    scorer = StudyScorer.load(path, include_archived=include_archived)
    scores = scorer.score(data["features"], data["offsets"], data["live"])
    return {
        **{name: value for name, value in data.items() if name != "features"},
        **scores,
    }


def measure(scored):
    names = [name for name, value in scored.items() if value.ndim == 2]
    summary = {}
    for subset, keep in (
        ("all", np.ones_like(scored["hf_stable"])),
        ("stable", scored["hf_stable"]),
    ):
        summary[subset] = {}
        for workload in (*WORKLOADS, "pooled"):
            mask = keep if workload == "pooled" else keep & (scored["workload"] == workload)
            y = scored["labels"][mask]
            if not len(y):
                summary[subset][workload] = {"steps": 0, "methods": {}}
                continue
            truth = np.arange(1, DEPTH + 1) <= y[:, None]
            methods = {}
            for name in names:
                reach = np.minimum.accumulate(scored[name][mask].astype(np.float64), axis=1)
                predicted = np.floor(reach.sum(axis=1) + 0.5).clip(0, DEPTH)
                methods[name] = {
                    "accuracy": float((predicted == y).mean()),
                    "mae": float(np.abs(predicted - y).mean()),
                    "brier": float(((reach - truth) ** 2).mean()),
                    "predicted_reach_by_depth": reach.mean(axis=0).tolist(),
                }
            summary[subset][workload] = {
                "steps": len(y),
                "eligible_prompts": int(len(np.unique(scored["prompt"][mask]))),
                "observed_reach_by_depth": truth.mean(axis=0).tolist(),
                "methods": methods,
            }
    return summary


def load_inputs(archive, development):
    split = json.loads((archive / "prompt-split.json").read_text())
    if set(split) != set(WORKLOADS):
        raise ValueError("archive split does not have the expected workloads")
    archived_keys = [
        key for workload in WORKLOADS for role in ("train", "test") for key in split[workload][role]
    ]
    if len(archived_keys) != 64 or len(set(archived_keys)) != 64:
        raise ValueError("incomplete or overlapping archive split")
    original, extension, heldout = {}, {}, {}
    fresh_keys = set()
    hashes = {str(archive / "prompt-split.json"): sha256(archive / "prompt-split.json")}
    for workload in WORKLOADS:
        if any(len(split[workload][role]) != 16 for role in ("train", "test")):
            raise ValueError(f"unexpected archive split size in {workload}")
        original[workload], inputs = load_streams(archive / workload, split[workload]["train"])
        hashes.update(inputs)
        if development is None:
            heldout[workload], inputs = load_streams(archive / workload, split[workload]["test"])
            hashes.update(inputs)
            continue
        path = development / workload
        keys = {file.stem.removeprefix("trace-") for file in path.glob("trace-*.npz")}
        if len(keys) != 32 or keys.intersection(archived_keys) or keys.intersection(fresh_keys):
            raise ValueError(f"incomplete or overlapping development set in {workload}")
        fresh_keys.update(keys)
        extension[workload], inputs = load_streams(path, keys)
        hashes.update(inputs)
    return original, extension, heldout, hashes


def study(archive, development, output):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    original, extension, heldout, hashes = load_inputs(archive, development)
    exploratory = development is None
    cv = original if exploratory else extension
    assignment = fold_keys(cv)
    output.mkdir()
    archive_checkpoint = archive / "predictor.pt"
    shutil.copyfile(archive_checkpoint, output / "archived.pt")
    hashes[str(archive_checkpoint)] = sha256(archive_checkpoint)
    write_json(output / "inputs.json", hashes)
    write_json(output / "folds.json", assignment)

    predictions = []
    train_sizes = {}
    for fold, held in enumerate(assignment):
        train, valid = {}, {}
        for workload in WORKLOADS:
            train[workload] = {} if exploratory else original[workload].copy()
            train[workload].update(
                {key: stream for key, stream in cv[workload].items() if key not in held[workload]}
            )
            valid[workload] = {key: cv[workload][key] for key in held[workload]}
        path = output / f"fold_{fold}"
        train_sizes[path.name] = fit_group(path, rows(train))
        scored = score_rows(path, rows(valid), include_archived=not exploratory)
        scored["fold"] = np.full(len(scored["labels"]), fold)
        predictions.append(scored)

    combined = {
        name: np.concatenate([fold[name] for fold in predictions]) for name in predictions[0]
    }
    np.savez_compressed(output / "oof.npz", **combined)
    oof = measure(combined)
    eligible = list(VARIANTS) + ["dcut", "calibrated_confidence", "empirical"]
    if not exploratory:
        eligible.append("archived_dscale")
    primary = oof["all"]["pooled"]["methods"]
    selected = min(eligible, key=lambda name: (primary[name]["brier"], name))
    print(f"Frozen OOF selection: {selected} ({primary[selected]['brier']:.6f})", flush=True)

    final = {workload: original[workload] | extension.get(workload, {}) for workload in WORKLOADS}
    train_sizes["final"] = fit_group(output / "final", rows(final))
    metrics = {
        "mode": "exploratory" if exploratory else "independent",
        "selected": selected,
        "eligible": sorted(eligible),
        "training_steps": train_sizes,
        "training_prompts": {workload: sorted(final[workload]) for workload in WORKLOADS},
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "seeds": SEEDS,
        "fold_seed": FOLD_SEED,
        "concurrency": CONCURRENCY,
        "oof": oof,
        "python": sys.version,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    if exploratory:
        scored = score_rows(output / "final", rows(heldout), include_archived=True)
        np.savez_compressed(output / "heldout.npz", **scored)
        metrics["heldout"] = measure(scored)
    files = sorted(
        [output / "archived.pt", *output.glob("*/baselines.npz"), *output.glob("*/*.pt")]
    )
    metrics["checkpoint_hashes"] = {str(path.relative_to(output)): sha256(path) for path in files}
    write_json(output / "summary.json", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-model", required=True, type=Path)
    parser.add_argument("--development-model", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    study(args.archive_model, args.development_model, args.output)


if __name__ == "__main__":
    main()
