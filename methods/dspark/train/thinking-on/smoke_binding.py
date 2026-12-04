"""Authenticate the archived real trainer smoke before each 16-node training allocation."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import tarfile
from pathlib import Path

from pilot_gate import file_hash

JOB = "777616"
TESTED = "e291fdd4bdb77de1f42a32cfea0f8b85a885a0be"
UPSTREAM = "7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00"
PATCH = "2314568c56ec7185d7b0db22926761d6e082c455dd2dbe8cfb9fa41c5026ed50"
SCRIPT = "2f1cc00e1e608440c301a558a958dffc283b32c176c2a57db42a446504bf5302"
COMPONENTS = [
    "methods/dspark/train/thinking-on/" + x
    for x in (
        "pack_runtime.py",
        "smoke_runtime.py",
        "budget.py",
        "match_training.py",
        "export_training.py",
    )
]
COMPONENTS += [
    "methods/dspark/beverin/" + x for x in ("train_hooks.py", "train-node.sh", "env-vllm-alps.toml")
]


def fingerprint(source):
    return {name: file_hash(source / name) for name in COMPONENTS}


def trainer_identity(trainer):
    head = (
        subprocess.check_output(["git", "-C", str(trainer), "rev-parse", "HEAD"]).decode().strip()
    )
    patch = subprocess.check_output(["git", "-C", str(trainer), "diff", "--binary", "HEAD"])
    diff = hashlib.sha256(patch).hexdigest()
    if head != UPSTREAM or diff != PATCH:
        raise ValueError("actual trainer differs from the tested patched checkout")
    return {"revision": head, "git_diff_sha256": diff}


def bind(folder, code):
    provenance = folder.parent
    tested = code.parent / TESTED
    trainer = code.parents[1] / ("trainer-" + UPSTREAM)
    raw = provenance / ("receipt-smoke-" + JOB) / "result.json"
    result = json.loads(raw.read_text())
    if result != {
        "arrow_tensor_format": True,
        "verified_rank_updates": 3,
        "steps": 3,
        "complete": True,
    }:
        raise ValueError("unexpected original sampler smoke result")
    accounting = (
        subprocess.check_output(["sacct", "-nPX", "-j", JOB, "-o", "JobID,State,SubmitLine%3500"])
        .decode()
        .strip()
    )
    job, state, line = accounting.rstrip("|").split("|", 2)
    if job != JOB or state != "COMPLETED":
        raise ValueError("smoke has no matching completed Slurm allocation")
    argv = shlex.split(line)
    launch = provenance / ("receipt-smoke-" + TESTED + ".sbatch")
    exports = next(x for x in argv if x.startswith("--export=")).split(",")[1:]
    effective = dict(x.split("=", 1) for x in exports)
    if (
        Path(argv[-1]) != launch
        or file_hash(launch) != SCRIPT
        or effective["CODE"] != str(tested)
        or effective["TRAINER"] != str(trainer)
        or effective["DATA"] != str(provenance.parent)
    ):
        raise ValueError("immutable smoke submission or trainer path differs from tested run")
    archive = provenance / ("source-" + TESTED + ".tar.gz")
    actual = fingerprint(tested)
    with tarfile.open(str(archive)) as tar:
        for name in COMPONENTS:
            if hashlib.sha256(tar.extractfile(name).read()).hexdigest() != actual[name]:
                raise ValueError("archived tested source differs: " + name)
    receipt = {
        "job_id": JOB,
        "tested_revision": TESTED,
        "slurm_accounting": accounting,
        "tested_components": actual,
        "trainer": trainer_identity(trainer),
        "launcher_sha256": SCRIPT,
        "source_archive_sha256": file_hash(archive),
        "original_receipt_sha256": file_hash(raw),
        "complete": True,
        "steps": 3,
        "verified_rank_updates": 3,
    }
    folder.mkdir(exist_ok=True)
    out = folder / "result.json"
    if out.is_file():
        if json.loads(out.read_text()) != receipt:
            raise ValueError("previous smoke binding differs")
    else:
        tmp = out.with_suffix(".pending")
        tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        os.replace(str(tmp), str(out))


def verify(folder, code):
    item = json.loads((folder / "result.json").read_text())
    trainer = code.parents[1] / ("trainer-" + UPSTREAM)
    raw = folder.parent / ("receipt-smoke-" + JOB) / "result.json"
    if (
        item.get("job_id") != JOB
        or item.get("tested_revision") != TESTED
        or item.get("complete") is not True
        or item["verified_rank_updates"] != 3
        or item.get("tested_components") != fingerprint(code)
        or item["original_receipt_sha256"] != file_hash(raw)
        or item["launcher_sha256"] != SCRIPT
        or item.get("trainer") != trainer_identity(trainer)
    ):
        raise ValueError("tested runtime does not match the training allocation")
    return file_hash(folder / "result.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("operation", choices=("bind", "verify"))
    ap.add_argument("folder", type=Path)
    ap.add_argument("code", type=Path)
    args = ap.parse_args()
    if args.operation == "bind":
        bind(args.folder, args.code)
    print(verify(args.folder, args.code))
