"""Retry an interrupted paired allocation and assemble a complete analysis view."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

JOB = re.compile(r"([0-9]+)(?:;[a-zA-Z0-9_-]+)?")
RECOVERABLE = {"PREEMPTED", "CANCELLED", "NODE_FAIL", "BOOT_FAIL", "TIMEOUT"}
ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "SUSPENDED"}
ACCOUNTING = "JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,NodeList,Account,Partition,Start,End"


class AccountingPending(RuntimeError):
    """Slurm has accepted receipts its accounting service has not reported yet."""


@dataclass(frozen=True)
class Attempt:
    path: Path
    job: str
    state: str
    exit_code: str

    @property
    def completed(self) -> bool:
        return self.state == "COMPLETED" and self.exit_code == "0:0"


def job_id(path: Path) -> str:
    receipt = JOB.fullmatch(path.read_text().strip())
    if not receipt:
        raise ValueError(f"invalid Slurm job receipt at {path}")
    return receipt[1]


def attempts(stage_dir: Path) -> tuple[list[Attempt], str]:
    paths = {}
    for path in sorted(stage_dir.glob("*/block-*-part-*/job-id.txt")):
        identifier = job_id(path)
        if identifier in paths:
            raise ValueError(f"duplicate Slurm receipt for job {identifier}")
        paths[identifier] = path.parent
    if not paths:
        raise ValueError(f"no accepted jobs at {stage_dir}")
    raw = subprocess.check_output(
        ["sacct", "-X", "-P", "-j", ",".join(paths), "--format", ACCOUNTING], text=True
    )
    result = []
    for row in csv.DictReader(io.StringIO(raw), delimiter="|"):
        identifier = row["JobIDRaw"]
        if identifier in paths:
            result.append(
                Attempt(paths.pop(identifier), identifier, row["State"].split()[0], row["ExitCode"])
            )
    if paths:
        raise AccountingPending(f"missing Slurm accounting for jobs {', '.join(paths)}")
    return result, raw


def settings(stage_dir: Path) -> dict[str, str]:
    values = {}
    for line in (stage_dir / "initial" / "batch.txt").read_text().splitlines()[:6]:
        name, equal, value = line.partition("=")
        if equal:
            values[name] = value
    if values.get("stage") != stage_dir.name:
        raise ValueError("original launch receipt stage differs from the selected stage")
    return values


def submit(stage_dir: Path, original_job: str) -> None:
    jobs, accounting = attempts(stage_dir)
    target = [job for job in jobs if job.job == original_job]
    if len(target) != 1 or target[0].state not in RECOVERABLE:
        raise ValueError(f"job {original_job} is not a terminal interrupted allocation")
    source = target[0]
    counterparts = [job for job in jobs if job.path.name == source.path.name]
    if any(job.state not in RECOVERABLE for job in counterparts):
        raise ValueError(f"{source.path.name} already has an active or completed attempt")
    pins = settings(stage_dir)
    repo = Path(pins["checkout"])
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"], text=True
    )
    if revision != pins["revision"] or dirty:
        raise ValueError("the original checkout does not match its clean pinned revision")
    coordinates = re.fullmatch(r"block-([0-9]+)-part-([0-9]+)", source.path.name)
    if coordinates is None:
        raise ValueError(f"unrecognized paired allocation directory: {source.path}")
    block, part = coordinates.groups()
    out = stage_dir / f"retry-{original_job}" / source.path.name
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    raw = stage_dir.parent
    argv = [
        "sbatch", "--parsable", "--account=infra01", "--partition=normal",
        f"--time={pins['minutes']}", f"--job-name=paired8b-{stage_dir.name}-b{block}p{part}-retry",
        f"--output={out / 'job.out'}", str(repo / "experiments/system-8b/dspark-paired/run.sbatch"),
        str(repo), revision, str(raw), str(out), stage_dir.name,
        "--block", block, "--partition", part, "--partitions", pins["partitions"],
        "--corpus", str(raw / "corpus"),
    ]  # fmt: skip
    if stage_dir.name == "confirm":
        argv += ["--selection", str(stage_dir / "initial" / "selection.json")]
    (out / "submit-command.txt").write_text(shlex.join(argv) + "\n")
    (out / "prior-accounting.tsv").write_text(accounting)
    response = out / "submit-attempt.stdout"
    with response.open("x") as stdout, (out / "submit-attempt.stderr").open("x") as stderr:
        subprocess.run(argv, check=True, stdout=stdout, stderr=stderr, cwd=repo)
    identifier = job_id(response)
    (out / "job-id.txt").write_text(identifier + "\n")
    print(f"{identifier}\t{out}")


def completed_jobs(stage_dir: Path, jobs: list[Attempt]) -> list[Attempt]:
    if active := [job.job for job in jobs if job.state in ACTIVE]:
        raise ValueError(f"stage still has active Slurm jobs: {', '.join(active)}")
    blocks = 2 if stage_dir.name == "screen" else 5
    partitions = int(settings(stage_dir)["partitions"])
    selected = []
    for block in range(1, blocks + 1):
        for part in range(1, partitions + 1):
            name = f"block-{block}-part-{part}"
            viable = [job for job in jobs if job.path.name == name and job.completed]
            if len(viable) != 1:
                raise ValueError(
                    f"expected one complete allocation for {name}; found {len(viable)}"
                )
            job = viable[0]
            status = json.loads((job.path / "block-status.json").read_text())
            if status.get("complete") is not True:
                raise ValueError(f"missing successful block receipt for {job.job}")
            selected.append(job)
    return selected


def record_raw_checksums(attempt: Path) -> None:
    manifest = attempt / "SHA256SUMS"
    if manifest.exists():
        return
    with NamedTemporaryFile(mode="w", dir=attempt.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            for folder, subdirs, files in os.walk(attempt):
                subdirs[:] = [path for path in sorted(subdirs) if path != "cache"]
                for filename in sorted(files):
                    path = Path(folder) / filename
                    if path == manifest or path.is_symlink():
                        continue
                    with path.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    output.write(f"{digest}  {path.relative_to(attempt)}\n")
            output.flush()
            manifest.hardlink_to(temporary)
        finally:
            temporary.unlink()


def build_view(stage_dir: Path, out: Path) -> None:
    jobs, accounting = attempts(stage_dir)
    selected = completed_jobs(stage_dir, jobs)
    files = []
    for job in selected:
        # Follow the completed allocation's immutable planned matrix and ignore any
        # other cells with the same logical key left by an interrupted allocation.
        for deployment in json.loads((job.path / "matrix.json").read_text()):
            name = f"{deployment['arm']}-k{deployment['k']}"
            for cell in deployment["cells"]:
                path = job.path / name / "cells" / cell["id"]
                files.extend([path / "metadata.json", path / "summary.json"])
        files.append(job.path / "correctness.json")
    if bad := [path for path in files if not path.is_file()]:
        raise ValueError(f"complete block is missing {bad[0]}")
    for job in jobs:
        record_raw_checksums(job.path.parent)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for source in files:
        block = next(job.path for job in selected if source.is_relative_to(job.path))
        path = out / block.name / source.relative_to(block)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.hardlink_to(source)
    (out / "accounting.tsv").write_text(accounting)
    (out / "selected-attempts.json").write_text(
        json.dumps(
            {job.path.name: {"job_id": job.job, "path": str(job.path)} for job in selected},
            indent=2,
        )
        + "\n"
    )


def watch(stage_dir: Path, out: Path) -> None:
    """Wait for every logical block and recover a confirmed preemption once."""
    while True:
        try:
            jobs, _ = attempts(stage_dir)
            groups = {}
            for job in jobs:
                groups.setdefault(job.path.name, []).append(job)
            for name, group in groups.items():
                if any(job.completed or job.state in ACTIVE for job in group):
                    continue
                if len(group) != 1 or group[0].state != "PREEMPTED":
                    states = ", ".join(f"{job.job}={job.state}" for job in group)
                    raise RuntimeError(f"{name} needs inspection after {states}")
                with (stage_dir / "recovery.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    submit(stage_dir, group[0].job)
                break
            else:
                if all(any(job.completed for job in group) for group in groups.values()):
                    build_view(stage_dir, out)
                    return
        except (AccountingPending, subprocess.CalledProcessError) as error:
            if isinstance(error, subprocess.CalledProcessError) and error.cmd[0] != "sacct":
                raise
            print(error, flush=True)
        time.sleep(30)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("stage", choices=("screen", "confirm"))
    action = parser.add_subparsers(dest="command", required=True)
    action.add_parser("submit").add_argument("job")
    action.add_parser("view").add_argument("out", type=Path)
    action.add_parser("watch").add_argument("out", type=Path)
    args = parser.parse_args()
    stage_dir = args.campaign.resolve(strict=True) / args.stage
    if args.command == "submit":
        with (stage_dir / "recovery.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            submit(stage_dir, args.job)
    elif args.command == "view":
        build_view(stage_dir, args.out.resolve())
    else:
        watch(stage_dir, args.out.resolve())


if __name__ == "__main__":
    main()
