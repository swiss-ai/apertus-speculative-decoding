"""Verify two native 70B teachers against the same source and record the hardware of each shard."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from pilot_gate import admit, file_hash

PRIMARY = "49a461c01ab7172c79401c38b423c763c77554fe"
NATIVE_FIELDS = ("model_revision", "sampling", "mode", "template_sha256", "context_length")
RUNTIME_FIELDS = NATIVE_FIELDS + ("client_sha256", "image_sha256")
AMD_FIELDS = ("native_model_sha256", "tokenizer_sha256", "model_config_sha256")
MODEL_CONFIG = "fdc3e1d6c2bd2829d31910c002be742c4baada8f86a90c758b8d844b69b9aa96"
DECODER = "3336b94e92fcd4af14f5bb2caf03ecb1a65557ae92fa71a0d33dc0aa311fb18e"
TOKENIZER = "1f2f6198ea5789e5a90ec7c5ec5cf0d5242cf5b8de007105537c91d777581582"


def load(path):
    return json.loads(path.read_text())


def publish(path, record):
    """Put immutable, restart-safe evidence into a shared directory using link(2)."""
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(path.parent), mode="w", delete=False) as f:
        json.dump(record, f, sort_keys=True, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        staged = Path(f.name)
    try:
        try:
            os.link(str(staged), str(path))
        except FileExistsError:
            if load(path) != record:
                raise ValueError("immutable record differs: " + str(path)) from None
    finally:
        staged.unlink()


def pilot_rows(pilot, ready):
    records = {}
    contracts = {}
    for name, seal in ready["attempts"].items():
        path = pilot / name
        if path.stat().st_size != seal["bytes"] or file_hash(path) != seal["sha256"]:
            raise ValueError("pilot output has changed since sealing")
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    continue
                item = json.loads(line)
                key = item["primary_id"]
                rows = item["rows"]
                if (
                    key in records
                    or item["contract"] != ready["contract"]
                    or not rows
                    or any(r["id"] != f"{key}_gen{i}" for i, r in enumerate(rows))
                ):
                    raise ValueError("pilot row identity differs")
                first = rows[0]
                if first["status"] != "generated":
                    raise ValueError("pilot first-turn rendering unavailable")
                records[key] = first["input_ids"][: first["prompt_tokens"]]
                contracts.update({r["id"]: r["seed"] for r in rows})
    if len(records) != 192 or len(contracts) != 260:
        raise ValueError("pilot coverage differs from frozen first 192 conversations")
    return records, contracts


def weight_hashes(launch):
    entries = {}
    for line in (launch / "runtime-sha256.txt").read_text().splitlines():
        digest, filename = line.split(None, 1)
        name = Path(filename.strip()).name
        if name.endswith(".safetensors"):
            if not re.fullmatch(r"[a-f0-9]{64}", digest) or name in entries:
                raise ValueError("malformed native target weight receipt")
            entries[name] = digest
    if not entries:
        raise ValueError("no byte-verified target weights")
    return entries


def completed_pilot(pilot, job, revision, ready, query=subprocess.check_output):
    marker = pilot / "PILOT_COMPLETE.json"
    proof = load(marker)
    launch = "launch-" + job
    expected = {
        "schema": "beverin-native-teacher-pilot-v1",
        "job": job,
        "revision": revision,
        "source_sha256": ready["source_sha256"],
        "ready_sha256": file_hash(pilot / "READY.json"),
        "contract": ready["contract"],
        "native_context_sha256": file_hash(pilot / launch / "native-context.json"),
        "runtime_sha256": file_hash(pilot / launch / "runtime-sha256.txt"),
    }
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError("native pilot completion marker does not match its runtime evidence")
    files = proof["files"]
    required = {
        launch + "/" + n
        for n in (
            "native-context.json",
            "runtime-sha256.txt",
            "runtime.json",
            "environment.toml",
            "run.txt",
            "serve-command.txt",
            "client-command.txt",
        )
    }
    if not required <= set(files) or not any(
        n.startswith("native-probe-" + job + "-") for n in files
    ):
        raise ValueError("native pilot completion marker omitted evidence")
    for name, digest in files.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or file_hash(pilot / path) != digest:
            raise ValueError("sealed Beverin pilot evidence changed")
    result = (
        query(["sacct", "-nPX", "-j", job, "-o", "Cluster,JobID,State,ExitCode,Partition,Account"])
        .decode()
        .strip()
    )
    rows = [line.strip().rstrip("|").split("|") for line in result.splitlines()]
    if rows != [["alps-beverin", job, "COMPLETED", "0:0", "mi300", "infra01"]]:
        raise ValueError("no matching successful 70B pilot in Beverin Slurm accounting")
    return {
        "pilot_complete_sha256": file_hash(marker),
        "pilot_completion_schema": proof["schema"],
        "slurm": rows[0],
    }


def bind_amd(data, revision_dir, job, image_sha, implementation_sha):
    baseline = load(data / "control/pilot-admitted.json")
    ref_folder = data / "pilots" / PRIMARY
    released = load(ref_folder / "READY.json")
    if (
        baseline["ready_sha256"] != file_hash(ref_folder / "READY.json")
        or baseline["job"] != "4107741"
    ):
        raise ValueError("unexpected Clariden reference pilot")
    if not re.fullmatch(r"[a-f0-9]{64}", image_sha) or not re.fullmatch(
        r"[a-f0-9]{64}", implementation_sha
    ):
        raise ValueError("expected immutable ROCm image and installed model implementation hashes")
    rev = revision_dir.name
    other = admit(
        data, revision_dir, rev, {job}, pilot_root="pilots-beverin", image_sha256=image_sha
    )
    folder = data / "pilots-beverin" / rev
    ready = load(folder / "READY.json")
    completion = completed_pilot(folder, job, rev, ready)
    for k in NATIVE_FIELDS + ("source_sha256", "covered_ids_sha256"):
        if released[k] != ready[k]:
            raise ValueError("native generation contract differs: " + k)
    ref_rows = pilot_rows(ref_folder, released)
    actual_rows = pilot_rows(folder, ready)
    if actual_rows != ref_rows:
        raise ValueError("first-turn native prompts or deterministic per-turn seeds differ")
    for name, sha in baseline["launch_and_probe_sha256"].items():
        if file_hash(ref_folder / name) != sha:
            raise ValueError("Clariden pilot evidence changed")
    weights = weight_hashes(ref_folder / ("launch-" + baseline["job"]))
    launch = folder / ("launch-" + job)
    if (
        weight_hashes(launch) != weights
        or ready["tokenizer_sha256"] != TOKENIZER
        or ready["native_model_sha256"] != implementation_sha
        or ready["model_config_sha256"] != MODEL_CONFIG
    ):
        raise ValueError("ROCm runtime or target-weight identity differs")
    runtime_text = (launch / "runtime-sha256.txt").read_text()
    if any(
        not any(line.startswith(sha + " ") for line in runtime_text.splitlines())
        for sha in (
            DECODER,
            TOKENIZER,
            implementation_sha,
            image_sha,
            ready["template_sha256"],
            ready["model_config_sha256"],
        )
    ):
        raise ValueError("ROCm runtime omitted a byte-verified component")
    context = load(launch / "native-context.json")
    if (
        context.get("rendered_prompt_tokens"),
        context.get("dynamic_max_tokens"),
        context.get("completion_tokens"),
    ) != (262143, 1, 1):
        raise ValueError("native ROCm 262144-context probe failed")
    sources = [
        "methods/dspark/beverin/" + n
        for n in (
            "teacher-node.sh",
            "teacher-runtime.py",
            "teacher-context.py",
            "env-teacher-native.toml",
        )
    ]
    sources += ["methods/dspark/train/thinking-on/regenerate.py"]
    if not any(
        line.startswith(DECODER + " ") and line.rstrip().endswith("/apertus.py")
        for line in runtime_text.splitlines()
    ):
        raise ValueError("unexpected native ROCm decoder implementation")
    validated = {
        **completion,
        "native_decoder_sha256": DECODER,
        "runtime_source_sha256": {name: file_hash(revision_dir / name) for name in sources},
        "native_context_sha256": file_hash(launch / "native-context.json"),
        **other,
        "cluster": "beverin",
        "clariden_admission_sha256": file_hash(data / "control/pilot-admitted.json"),
        "dataset_sha256": file_hash(data / "source/prompts/SHA256SUMS"),
        "tokenizer_sha256": TOKENIZER,
        "native_model_sha256": implementation_sha,
        "weight_files": weights,
        "matched_first_turn_native_prompts": len(actual_rows[0]),
        "matched_seeded_turns": len(actual_rows[1]),
        "fingerprint": {k: ready[k] for k in RUNTIME_FIELDS + AMD_FIELDS},
        "generation_source": str(revision_dir),
    }
    result = data / "teacher-handoff/admissions" / (rev + ".json")
    publish(result, validated)
    return result


def hash_record(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def expected_part_runtime(data, part, ready):
    handoff = data / "teacher-handoff"
    cert = handoff / "published" / (f"part-{part:03d}.json")
    if not cert.exists():
        record = load(data / "control/pilot-admitted.json")
        fields = dict(record["fingerprint"], mode="on", context_length=262144)
        cluster = "clariden"
    else:
        rec = load(cert)
        if rec.get("part") != part or rec["ready_sha256"] != file_hash(
            data / "parts" / f"part-{part:03d}" / "READY.json"
        ):
            raise ValueError("canonical READY differs from the granted destination publication")
        approval = handoff / "admissions" / (rec["runtime_revision"] + ".json")
        if file_hash(approval) != rec["admission_sha256"]:
            raise ValueError("destination pilot admission changed")
        fields = load(approval)["fingerprint"]
        cluster = "beverin"
    keys = RUNTIME_FIELDS + (
        ("native_model_sha256", "tokenizer_sha256") if cluster == "beverin" else ()
    )
    if any(ready.get(k) != fields.get(k) for k in keys):
        raise ValueError(f"part {part} does not match its admitted {cluster} runtime")
    return cluster, {k: ready[k] for k in keys}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("campaign", "source"):
        p.add_argument(arg, type=Path)
    for arg in ("job", "image_sha256", "native_model_sha256"):
        p.add_argument(arg)
    a = p.parse_args()
    print(bind_amd(a.campaign, a.source, a.job, a.image_sha256, a.native_model_sha256))
