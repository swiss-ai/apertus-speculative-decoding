"""Bind measured serving costs to the frozen study and a same-device probe."""

import hashlib
import json
from pathlib import Path

WORKLOADS = ("math-gsm8k", "probe-humaneval")
PROJECTION_MANIFEST_SHA256 = "624e6e76b905778c2c032d13461fdd8b9a91b60fcc2b4d3fe5d0e446e3a14d96"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def token_digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def corpus_record(path, rows):
    return {
        "path": str(path),
        "sha256": sha256(path),
        "task_ids": [row["id"] for row in rows],
        "prompt_sha256": [token_digest(row["prompt_ids"]) for row in rows],
    }


def runtime_record(run, model, identity):
    """Read manifests produced by the allocation's successful checksum checks."""
    head_manifest = run / "draft.sha256"
    if not head_manifest.exists():
        head_manifest = run / "heads.sha256"
    image = run / "image.sha256"
    target_manifest = run / f"{model}-target.sha256"
    return {
        **{key: identity[key] for key in ("target", "head", "engine", "torch", "gpu_uuid")},
        "image_sha256": image.read_text().split()[0],
        "target_manifest_sha256": sha256(target_manifest),
        "draft_manifest_sha256": sha256(head_manifest),
    }


def projection_digest(manifest, model):
    if sha256(manifest) != PROJECTION_MANIFEST_SHA256:
        raise ValueError("the frozen projection archive manifest changed")
    matches = [
        digest
        for digest, path in (line.split("  ", 1) for line in manifest.read_text().splitlines())
        if path.removeprefix("./") == f"{model}/math-gsm8k/projections.npz"
    ]
    if len(matches) != 1:
        raise ValueError(f"projection checksum missing or repeated for {model}")
    return matches[0]


def audit_profile(args, model, candidate):
    meta_path = args.profile.parent / "metadata.json"
    probes = json.loads(args.compatibility.read_text())
    meta = json.loads(meta_path.read_text())
    freeze = json.loads(args.study_freeze.read_text())
    split = json.loads(args.split_manifest.read_text())
    if freeze["evaluation"] != "confirmation" or freeze["split_manifest_sha256"] != sha256(
        args.split_manifest
    ):
        raise ValueError("profile must use the frozen fresh split")
    selected = freeze["models"][model]
    if candidate != selected["candidate"] or meta["candidate"] != candidate:
        raise ValueError("profile candidate differs from development winner")
    if not meta.get("fit_directory") or not selected.get("checkpoint_directory"):
        raise ValueError("profile and frozen fit directories must be recorded")
    expected_checkpoints = selected["checkpoint_sha256"]
    for file, digest in expected_checkpoints.items():
        if file == "archived.pt":
            if candidate != "archived_dscale" and not meta["archived_smoke"]:
                continue
            observed = meta["archived_predictor_sha256"]
        else:
            observed = meta["fit_files"].get(file.removeprefix("final/"))
        if observed != digest:
            raise ValueError(f"profile checkpoint differs from frozen {file}")
    if not expected_checkpoints or (
        candidate == "archived_dscale" and "archived.pt" not in expected_checkpoints
    ):
        raise ValueError("frozen predictor hashes are missing")
    if meta["projection_sha256"] != projection_digest(args.projection_manifest, model):
        raise ValueError("profile projections differ from frozen captures")

    expected_prompts = split["splits"]["development"][model]
    expected_tasks = split["task_ids"]["development"]
    for workload in WORKLOADS:
        observed = meta["development"][workload]
        path = Path(observed["path"])
        with path.open() as stream:
            current = corpus_record(path, [json.loads(line) for line in stream])
        if (
            current != observed
            or current["prompt_sha256"] != expected_prompts[workload]
            or current["task_ids"] != expected_tasks[workload]
        ):
            raise ValueError(f"profile corpus differs from frozen development {workload}")

    runtime = meta.get("runtime")
    if not runtime or not runtime["gpu_uuid"] or runtime != probes[model].get("runtime"):
        raise ValueError("profile runtime differs from the same-physical-GPU compatibility probe")
    if meta["ignore_eos"]:
        raise ValueError("a serving gate requires timing with natural stopping")
    contract = json.loads(args.contract.read_text())
    if (
        meta["contract_sha256"] != sha256(args.contract)
        or meta["eos_token_ids"] != contract["target"]["tokens"]["generation_eos_token_id"]
        or runtime["target"] != contract["source"]["authorized_checkpoint"]
    ):
        raise ValueError(
            "profile target or stopping configuration differs from the target contract"
        )
    return (
        {
            "metadata_sha256": sha256(meta_path),
            "study_freeze_sha256": sha256(args.study_freeze),
            "split_manifest_sha256": sha256(args.split_manifest),
            "projection_manifest_sha256": sha256(args.projection_manifest),
            "compatibility_sha256": sha256(args.compatibility),
            "contract_sha256": meta["contract_sha256"],
            "phase_instrumentation": meta["phase_instrumentation"],
            "runtime": runtime,
        "frozen_checkpoint_directory": selected["checkpoint_directory"],
        "measured_fit_directory": meta["fit_directory"],
        },
        expected_prompts,
        probes[model],
    )
