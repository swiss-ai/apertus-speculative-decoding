"""Verify two native 70B teachers against the same source and record the hardware of each shard."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from pilot_gate import file_hash

PRIMARY = "49a461c01ab7172c79401c38b423c763c77554fe"
NATIVE_FIELDS = ("model_revision", "sampling", "mode", "template_sha256", "context_length")
RUNTIME_FIELDS = NATIVE_FIELDS + ("client_sha256", "image_sha256")
AMD_FIELDS = ("native_model_sha256", "tokenizer_sha256", "model_config_sha256")
MODEL_CONFIG = "fdc3e1d6c2bd2829d31910c002be742c4baada8f86a90c758b8d844b69b9aa96"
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


def verified_comparison(data, ref_folder, folder, job, revision, query=subprocess.check_output):
    """Consume the paired analysis and its final certificate. They own scientific pilot QA."""
    path = data / "teacher-handoff/pilots" / job / "paired-platform.json"
    aggregate = load(path)
    left = load(ref_folder / "READY.json")
    right = load(folder / "READY.json")
    cert_path = folder / "PILOT_COMPLETE.json"
    cert = load(cert_path)
    if any(
        aggregate["coverage"].get(k) != v
        for k, v in {
            "conversations": 192,
            "turns": 260,
            "first_turn_exact_prompt_tokens": 192,
            "both_generated_with_verified_seeds": 260,
        }.items()
    ):
        raise ValueError("paired native pilot population or seed coverage differs")
    left_run = aggregate["runs"]["clariden"]
    right_run = aggregate["runs"]["beverin"]
    for run, ready, pilot, expected_job in (
        (left_run, left, ref_folder, "4107741"),
        (right_run, right, folder, job),
    ):
        if (
            str(run["job"]) != expected_job
            or str(ready["job"]) != expected_job
            or file_hash(pilot / "READY.json") != run["ready_sha256"]
        ):
            raise ValueError("paired analysis and protected pilot identity disagree")
    settings = aggregate["common_settings"]
    source = data / "source/prompts/parts/part-000.jsonl"
    if settings["source_sha256"] != file_hash(source) or any(
        settings[k] != left[k] or settings[k] != right[k]
        for k in ("source_sha256", "covered_ids_sha256")
    ):
        raise ValueError("paired analysis and frozen prompt population disagree")
    if (
        right_run["pilot_complete_sha256"] != file_hash(cert_path)
        or cert["job"] != job
        or cert["revision"] != revision
        or cert["ready_sha256"] != right_run["ready_sha256"]
        or cert["schema"] != "beverin-native-teacher-pilot-v1"
    ):
        raise ValueError("final native-context certificate is not bound to the paired readout")
    launch = folder / ("launch-" + job)
    if (
        file_hash(launch / "runtime-sha256.txt") != cert["runtime_sha256"]
        or file_hash(launch / "native-context.json") != cert["native_context_sha256"]
    ):
        raise ValueError("certified runtime or long-context evidence changed after comparison")
    if any(right_run[k] != right[k] for k in ("image_sha256", "client_sha256") + AMD_FIELDS):
        raise ValueError("paired analysis and reported production runtime differ")
    result = (
        query(["sacct", "-nPX", "-j", job, "-o", "Cluster,JobID,State,ExitCode,Partition,Account"])
        .decode()
        .strip()
    )
    rows = [line.strip().rstrip("|").split("|") for line in result.splitlines()]
    if rows != [["alps-beverin", job, "COMPLETED", "0:0", "mi300", "infra01"]]:
        raise ValueError("no matching successful 70B pilot in Beverin Slurm accounting")
    return {
        "paired_analysis_sha256": file_hash(path),
        "pilot_complete_sha256": file_hash(cert_path),
        "ready_sha256": right_run["ready_sha256"],
        "clariden_ready_sha256": left_run["ready_sha256"],
        "slurm": rows[0],
    }


def bind_amd(data, revision_dir, job, image_sha, implementation_sha):
    rev = revision_dir.name
    if not re.fullmatch(r"[a-f0-9]{40}", rev) or not re.fullmatch(r"\d+", job):
        raise ValueError("invalid immutable runtime revision or Slurm job")
    folder = data / "pilots-beverin" / rev
    ref = data / "pilots" / PRIMARY
    checks = verified_comparison(data, ref, folder, job, rev)
    ready = load(folder / "READY.json")
    baseline = load(data / "control/pilot-admitted.json")
    if (
        checks["clariden_ready_sha256"] != baseline["ready_sha256"]
        or ready["image_sha256"] != image_sha
        or ready["native_model_sha256"] != implementation_sha
        or ready["tokenizer_sha256"] != TOKENIZER
        or ready["model_config_sha256"] != MODEL_CONFIG
        or (revision_dir / "REVISION").read_text().strip() != rev
    ):
        raise ValueError("native pilot identities differ from the requested production runtime")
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
    source_hashes = {name: file_hash(revision_dir / name) for name in sources}
    if source_hashes[sources[-1]] != ready["client_sha256"]:
        raise ValueError("current production client differs from paired pilot")
    validated = {
        **checks,
        "cluster": "beverin",
        "job": job,
        "revision": rev,
        "runtime_source_sha256": source_hashes,
        "weight_files": weight_hashes(folder / ("launch-" + job)),
        "dataset_sha256": file_hash(data / "source/prompts/SHA256SUMS"),
        "fingerprint": {k: ready[k] for k in RUNTIME_FIELDS + AMD_FIELDS},
        "generation_source": str(revision_dir),
    }
    result = data / "teacher-handoff/admissions" / (rev + ".json")
    publish(result, validated)
    return result


def verify_admission_links(data, admission):
    rev, job = admission["revision"], admission["job"]
    pilot = data / "pilots-beverin" / rev
    pins = {
        data / "teacher-handoff/pilots" / job / "paired-platform.json": admission[
            "paired_analysis_sha256"
        ],
        pilot / "PILOT_COMPLETE.json": admission["pilot_complete_sha256"],
        pilot / "READY.json": admission["ready_sha256"],
        data / "pilots" / PRIMARY / "READY.json": admission["clariden_ready_sha256"],
        data / "source/prompts/SHA256SUMS": admission["dataset_sha256"],
    }
    if any(file_hash(path) != sha for path, sha in pins.items()):
        raise ValueError(
            "current pilot, certificate, comparison or source differs from production admission"
        )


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
        hold = handoff / "holds" / f"part-{part:03d}.json"
        grant = load(handoff / "grants" / (rec["final_job"] + ".json"))
        if (
            file_hash(hold) != rec["source_hold_sha256"]
            or grant.get("part") != part
            or any(
                grant.get(k) != rec[k]
                for k in ("slot", "runtime_revision", "admission_sha256", "source_hold_sha256")
            )
        ):
            raise ValueError("destination part lacks its exact source hold and grant")
        admitted = load(approval)
        verify_admission_links(data, admitted)
        fields = admitted["fingerprint"]
        cluster = "beverin"
    keys = RUNTIME_FIELDS + (AMD_FIELDS if cluster == "beverin" else ())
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
