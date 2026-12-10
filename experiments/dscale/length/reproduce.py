"""Verify the protected archive and replay published metrics from its checkpoints."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
from dvl import DEPTH, predictor
from fit import WORKLOADS, evaluate, split_rows

MODELS = ("4b", "8b")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f"checksum mismatch: {path}")


def verify_manifest(path, root, prefixes=None):
    rows = path.read_text().splitlines()
    if prefixes is not None:
        rows = [row for row in rows if row.split("  ", 1)[1].startswith(prefixes)]
    if not rows:
        raise ValueError(f"empty manifest: {path}")
    subprocess.run(
        ["sha256sum", "--strict", "-c", "-"],
        input="\n".join(rows) + "\n",
        text=True,
        check=True,
        cwd=root,
    )
    return len(rows)


def verify_archive(published):
    provenance = json.loads((published / "provenance.json").read_text())
    archive = Path(provenance["archive"]["root"])
    checked = {}
    for key in (
        "source_archive",
        "offline_package_audit",
        "execution_manifest",
        "target_trajectory_manifests",
    ):
        inputs = provenance[key]
        for spec in inputs.values() if key == "target_trajectory_manifests" else (inputs,):
            verify_digest(archive / spec["path"], spec["sha256"])
    for key in ("successful_run_manifest", "failed_launch_manifest"):
        spec = provenance["archive"][key]
        path = archive / spec["path"]
        verify_digest(path, spec["sha256"])
        checked[spec["path"]] = verify_manifest(path, path.parent)
    spec = provenance["execution_manifest"]
    path = archive / spec["path"]
    checked[spec["path"]] = verify_manifest(path, path.parent)
    for model, spec in provenance["target_trajectory_manifests"].items():
        checked[spec["path"]] = verify_manifest(
            archive / spec["path"], archive / "inputs" / model,
            ("captures/", "inputs/corpus-measured.jsonl"),
        )
    run = (archive / provenance["execution_manifest"]["path"]).parent
    for relative, expected in provenance["published_aggregate_sha256"].items():
        verify_digest(run / relative, expected)
        verify_digest(published / relative, expected)
    return run, checked


def load_holdout(path):
    split = json.loads((path / "prompt-split.json").read_text())
    all_keys = []
    primary, stable = {}, {}
    for workload in WORKLOADS:
        train_keys, test_keys = (split[workload][name] for name in ("train", "test"))
        expected = sorted(train_keys + test_keys)
        files = sorted((path / workload).glob("trace-*.npz"))
        if (
            len(expected) != 32
            or train_keys != expected[::2]
            or test_keys != expected[1::2]
            or [file.stem.removeprefix("trace-") for file in files] != expected
        ):
            raise ValueError(f"archived split or captures changed: {path} {workload}")
        all_keys.extend(expected)
        streams, stable_streams = {}, {}
        for key in test_keys:
            with np.load(path / workload / f"trace-{key}.npz", allow_pickle=False) as trace:
                x, y, positions, flag = (
                    trace[name] for name in ("features", "labels", "offsets", "hf_stable")
                )
            if (
                x.shape != (len(y), DEPTH * 114)
                or not np.isfinite(x).all()
                or np.any((y < 0) | (y > DEPTH))
                or len(y) == 0
                or flag.shape != y.shape
                or flag.dtype != np.bool_
                or positions.shape != y.shape
                or positions[0] != 0
                or not np.array_equal(np.diff(positions), 1 + y[:-1])
            ):
                raise ValueError(f"invalid archived trace: {path} {workload} {key}")
            streams[key] = x, y
            stable_streams[key] = x[flag], y[flag]
        primary[workload] = split_rows(streams, test_keys)
        stable[workload] = split_rows(stable_streams, test_keys)
    if len(all_keys) != len(set(all_keys)):
        raise ValueError(f"duplicate archived prompt keys: {path}")
    return {"holdout": primary, "hf_stable_holdout": stable}


def verify_metrics(actual, expected, path=""):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"metric keys differ at {path}")
        for name, value in expected.items():
            verify_metrics(actual[name], value, f"{path}/{name}")
    elif isinstance(expected, float):
        # CPU inference can differ slightly across torch builds and BLAS kernels.
        if not math.isclose(actual, expected, abs_tol=1e-5, rel_tol=0):
            raise ValueError(f"metric differs at {path}: {actual} != {expected}")
    elif actual != expected:
        raise ValueError(f"count differs at {path}: {actual} != {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("published", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run, hashes = verify_archive(args.published)
    result = {"verified_manifest_entries": hashes, "models": {}}
    for model in MODELS:
        model_path = run / model
        checkpoint = model_path / "predictor.pt"
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net = predictor()
        net.load_state_dict(weights["model"])
        net.eval()
        published = json.loads((args.published / model / "comparison.json").read_text())
        replay = {}
        for sample, batches in load_holdout(model_path).items():
            replay[sample] = evaluate(net, weights["mean"], weights["std"], batches)
            verify_metrics(replay[sample], published[sample], f"{model}/{sample}")
        result["models"][model] = {"predictor_sha256": digest(checkpoint), **replay}
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
