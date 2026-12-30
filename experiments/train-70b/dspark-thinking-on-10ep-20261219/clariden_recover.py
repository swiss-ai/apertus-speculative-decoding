"""Make a separate restart copy at the last save of preempted Clariden job 4346115."""

import json
import os
import re
import shutil
import sys
from pathlib import Path

from clariden_stage import JOBS, RESULTS, log_files
from epoch_results import CHECKPOINT_FILES, checked_validation, pinned_schedule, read
from pilot_gate import file_hash
from ten_preflight import active_marker

PREEMPTED = "4346115"
PARENT = "4344824"
START = 21524
SAVED = 21993
OBSERVED = 22046
PROOF = RESULTS / PREEMPTED / "finish"
BASE = RESULTS / PARENT / "finish"
FINISH_SHA = "21ea372391c3e3db1390277fa36dc25665825a82abf7116512c260711b878ed0"
SCHEDULER_SHA = "8048757d271a38454a9f9bca406a3f188920a5bbfddd13fa6969ff4a586431c9"


def save(path, record):
    with path.open("x") as f:
        print(json.dumps(record, indent=2, sort_keys=True), file=f)


def checked_copy(src, dst, expected):
    if src.is_symlink() or not src.is_file() or dst.exists() or dst.is_symlink():
        raise ValueError(f"unexpected path for {src.name}")
    dst.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src, dst)
    if src.samefile(dst) or file_hash(dst) != expected:
        raise ValueError(f"copy mismatch for {src.name}")


def copy_log(src, dst, expected, rank):
    """Verify the full historical file before selecting its committed prefix."""
    if src.is_symlink() or not src.is_file() or file_hash(src) != expected:
        raise ValueError("receipt source changed")
    dst.parent.mkdir(exist_ok=True, parents=True)
    with src.open("rb") as stream, dst.open("xb") as out:
        for step in range(START + 1, OBSERVED + 1):
            line = stream.readline()
            if not line.endswith(b"\n"):
                raise ValueError("truncated rank log")
            row = json.loads(line)
            if row["step"] != step or row["rank"] != rank:
                raise ValueError("out-of-order or wrong-rank receipt")
            if step <= SAVED:
                out.write(line)
        if stream.read(1):
            raise ValueError("unexpected additional receipt")


def cuda_logs(job, prefix, ranks):
    manifest = RESULTS / job / "finish/runtime.sha256"
    files = {}
    for row in manifest.read_text().splitlines():
        digest, name = row.split("  ", 1)
        key = name.removeprefix(prefix)
        match = re.fullmatch(rf"deployments/{job}/consumed-rank(\d{{3}})-pid\d+\.jsonl", key)
        if name != key and match:
            rank = int(match[1])
            if rank in files:
                raise ValueError("multiple logs for the same rank")
            files[rank] = (key, digest)
    if sorted(files) != list(range(ranks)):
        raise ValueError("incomplete rank ledger")
    return files


def verify_counts(counts, step, span, previous):
    if (
        counts["verified_rank_updates"] != step * 32
        or counts["replicas"] != 32
        or counts["replayed_rank_updates"] != 0
        or counts["off_examples"]
        or counts["off_tokens"]
        or counts["off_sampled_anchors"]
        or counts["on_sampled_anchors"] != counts["sampled_anchors"]
        or span["last_update"] != step
        or span["initial_step"] != START
        or any(
            counts[k] != previous[k] + span[k]
            for k in ("on_tokens", "on_examples", "sampled_anchors")
        )
    ):
        raise ValueError("wrong consumption at recovery boundary")


def stage(source, run, packs):
    from export_training import audit_consumption

    plan = pinned_schedule()
    if source.name != "opb70b-on-10ep-dec22" or run.name != source.name or run.exists():
        raise ValueError("expected a fresh run copy")
    if not os.statvfs(source).f_flag & os.ST_RDONLY:
        raise ValueError("the interrupted run must be read-only")
    dep = source / "deployments" / PREEMPTED
    root = source / "checkpoints"
    live = root / "0"
    marker = active_marker(root, PREEMPTED, SAVED, plan)
    audit = read(PROOF / "job-audit-summary.json")
    if (
        file_hash(PROOF / "manifest.sha256") != FINISH_SHA
        or file_hash(dep / "job-audit.json") != audit["audit_sha256"]
        or audit["errors"] != ["srun return code 143"]
        or audit["return_code"] != 143
        or audit["final_state"] != read(live / "training_state.json")
        or marker != read(PROOF / "verified-finite.json")
        or marker["job_id"] != PREEMPTED
        or (root / "numerical-failure.json").exists()
        or (root / "epochs/epoch-1").exists()
        or (dep / "segment-receipts.json").exists()
    ):
        raise ValueError("expected the archived interruption and no later results")
    before = read(BASE / "segment-receipts.json")
    observed = audit_consumption(source / "deployments", packs, OBSERVED, plan)
    verify_counts(observed, OBSERVED, read(PROOF / "observed-through-22046.json"), before)

    run.mkdir(parents=True)
    fresh = run / "checkpoints"
    hashes = {name: file_hash(live / name) for name in CHECKPOINT_FILES}
    for name, pin in (
        ("config.json", file_hash(PROOF / "checkpoint-config.json")),
        ("training_state.json", file_hash(PROOF / "final-training-state.json")),
        ("scheduler_state_dict.pt", SCHEDULER_SHA),
    ):
        if hashes[name] != pin:
            raise ValueError("changed " + name)
    hashes["verified-finite.json"] = file_hash(PROOF / "verified-finite.json")
    for name, digest in hashes.items():
        checked_copy(live / name, fresh / "0" / name, digest)
    checked_copy(
        root / "rollback-ledger.json",
        fresh / "rollback-ledger.json",
        file_hash(PROOF / "rollback-ledger.json"),
    )
    checked_copy(source / "seed.json", run / "seed.json", file_hash(PROOF / "seed.json"))
    archive = Path("epochs/epoch-0")
    epoch = RESULTS / "826444/epoch-1/validation/validation.json"
    item = read(epoch)
    for key, digest in {
        **item["sha256"],
        "model.safetensors": item["model_sha256"],
        "validation.json": file_hash(epoch),
    }.items():
        checked_copy(root / archive / key, fresh / archive / key, digest)
    checked_validation(fresh / archive, 0, plan, check_weights=True)

    for job in JOBS:
        for name, digest in log_files(job, plan["ranks"]):
            checked_copy(source / name, run / name, digest)
    for job, index in ((PARENT, 2), (PREEMPTED, 3)):
        prefix = str(source.relative_to(source.parents[index])) + "/"
        for rank, (name, digest) in cuda_logs(job, prefix, plan["ranks"]).items():
            if job == PARENT:
                checked_copy(source / name, run / name, digest)
            else:
                copy_log(source / name, run / name, digest, rank)
    dest = run / "deployments" / PREEMPTED
    for name in (
        "runtime-admission.json",
        "initial-training-state.json",
        "final-training-state.json",
    ):
        checked_copy(dep / name, dest / name, file_hash(PROOF / name))
    checked_copy(dep / "job-audit.json", dest / "job-audit.json", audit["audit_sha256"])
    retained = audit_consumption(run / "deployments", packs, SAVED, plan)
    verify_counts(retained, SAVED, read(PROOF / "retained-through-21993.json"), before)
    save(
        run / "recovery.json",
        dict(
            job_id=os.environ["SLURM_JOB_ID"],
            source=str(source),
            destination=str(run),
            preempted_job=PREEMPTED,
            interrupted_manifest_sha256=FINISH_SHA,
            observed_step=OBSERVED,
            saved_step=SAVED,
            first_update=SAVED + 1,
            unsaved_updates=OBSERVED - SAVED,
            files=hashes,
            observed=observed,
            retained=retained,
            receipt_hashes={
                str(f.relative_to(run)): file_hash(f)
                for f in sorted(run.glob("deployments/*/consumed-rank*-pid*.jsonl"))
            },
        ),
    )


def finish(run):
    dep = run / "deployments" / PREEMPTED
    scan = read(dep / "finiteness-scan.json")
    result = read(run / "recovery.json")
    marker = active_marker(run / "checkpoints", PREEMPTED, SAVED, pinned_schedule())
    if (
        scan["finite"] is not True
        or scan["scan_job_id"] != result["job_id"]
        or scan["scan_job_id"] != os.environ["SLURM_JOB_ID"]
        or scan["checkpoint"] != str(run / "checkpoints/0")
        or scan["verified_finite_marker"] != marker
        or scan["sha256"] != {k: result["files"][k] for k in CHECKPOINT_FILES}
        or marker != read(PROOF / "verified-finite.json")
    ):
        raise ValueError("recovery copy failed independent scan")
    save(
        dep / "segment-receipts.json",
        dict(
            job_id=PREEMPTED,
            scan_job_id=scan["scan_job_id"],
            initial_step=START,
            global_step=SAVED,
            requested_stop_reached=False,
            total_updates=pinned_schedule()["total_updates"],
            next_learning_rates=marker["learning_rates"],
            scan_sha256=file_hash(dep / "finiteness-scan.json"),
            **result["retained"],
        ),
    )


if __name__ == "__main__":
    original, dest = map(Path, sys.argv[2:])
    if sys.argv[1] == "stage":
        stage(original, dest, Path(os.environ["DSPARK_TRAIN_PACKS"]))
    elif sys.argv[1] == "finish":
        finish(dest)
    else:
        raise ValueError("expected stage or finish")
