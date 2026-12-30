"""Seed an isolated CUDA continuation from the last audited Beverin state."""

import json
import os
import re
import shutil
from pathlib import Path

from epoch_results import checked_validation, pinned_schedule, read
from pilot_gate import file_hash
from ten_preflight import verify_resume

RESULTS = Path(__file__).resolve().parents[3] / "results/70b/dspark/thinking-on-10ep-20261222"
JOBS = ("818837", "819925", "820251", "826444", "826445")
STEP = 21460
STOP = 21524


def log_files(job, ranks):
    paths = {}
    manifest = RESULTS / job / "finish/runtime.sha256"
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        match = re.fullmatch(rf"deployments/{job}/consumed-rank(\d{{3}})-pid\d+\.jsonl", name)
        if match:
            rank = int(match[1])
            if rank in paths:
                raise ValueError("duplicate rank in " + job)
            paths[rank] = (name, digest)
    if sorted(paths) != list(range(ranks)):
        raise ValueError("incomplete provenance for " + job)
    return paths.values()


def copies():
    plan = pinned_schedule()
    finish = RESULTS / JOBS[-1] / "finish"
    scan = read(finish / "finiteness-scan.json")
    for name, digest in scan["sha256"].items():
        yield "checkpoints/0/" + name, digest
    yield "checkpoints/0/verified-finite.json", file_hash(finish / "verified-finite.json")
    yield "checkpoints/rollback-ledger.json", file_hash(finish / "rollback-ledger.json")
    proof = RESULTS / "826444/epoch-1/validation/validation.json"
    validation = read(proof)
    for name, digest in validation["sha256"].items():
        yield "checkpoints/epochs/epoch-0/" + name, digest
    yield "checkpoints/epochs/epoch-0/model.safetensors", validation["model_sha256"]
    yield "checkpoints/epochs/epoch-0/validation.json", file_hash(proof)
    for job in JOBS:
        yield from log_files(job, plan["ranks"])


def seed(source, dest):
    if dest.resolve().is_relative_to(source.resolve()) or dest.is_symlink():
        raise ValueError("expected an independent destination")
    scan = file_hash(RESULTS / JOBS[-1] / "finish/finiteness-scan.json")
    result = verify_resume(source, JOBS[-1], STEP, STOP, scan, full=True)
    dest.mkdir(parents=True)
    files = {}
    for name, digest in copies():
        src = source / name
        dst = dest / name
        if src.is_symlink() or not src.is_file() or dst.exists():
            raise ValueError("invalid input or duplicate copy " + name)
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dst)
        if src.samefile(dst) or file_hash(dst) != digest:
            raise ValueError("inconsistent copy " + name)
        files[name] = digest
    epoch = dest / "checkpoints/epochs/epoch-0"
    checked_validation(epoch, 0, pinned_schedule(), check_weights=True)
    result.update(source=str(source), destination=str(dest), copied_files=files)
    with (dest / "seed.json").open("x") as stream:
        print(json.dumps(result, indent=2, sort_keys=True), file=stream)


if __name__ == "__main__":
    name = "opb70b-on-10ep-dec22"
    source = Path(os.environ["ORIGINAL_RUN"])
    if source.name != name or not os.statvfs(source).f_flag & os.ST_RDONLY:
        raise RuntimeError("expected the read-only production run")
    seed(source, Path(os.environ["WORK"]) / "runs" / name)
