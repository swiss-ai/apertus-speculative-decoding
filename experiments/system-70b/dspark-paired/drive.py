"""Advance the pinned 70B allocation stages after reviewing Slurm and run artifacts."""

from __future__ import annotations

import argparse
import fcntl
import re
import subprocess
import sys
import time
from pathlib import Path

from apertus_bench.dspark_paired import BLOCKS, read_json

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run-paired.py"
SUBMIT = HERE / "submit.sh"
TOOL = [sys.executable, "-m", "apertus_bench.dspark_paired"]
ALL_TERMINAL = {
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
    "PREEMPTED", "REVOKED", "TIMEOUT",
}


class WaitWindowExpired(TimeoutError):
    pass


class Deadline:
    def __init__(self, hours: float, poll: float) -> None:
        self.deadline = time.monotonic() + hours * 3600
        self.poll = poll

    def remaining(self) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise WaitWindowExpired("controller wait window ended; allocations remain active")
        return remaining

    def wait(self) -> None:
        time.sleep(min(self.poll, self.remaining()))


def run(*args: str | Path) -> None:
    subprocess.run(args, check=True)


def allocation_state(ids: list[str]) -> dict[str, str]:
    command = [
        "sacct", "-X", "--noheader", "--parsable2", "--jobs", ",".join(ids),
        "--format", "JobIDRaw,State",
    ]
    status = dict.fromkeys(ids, "UNKNOWN")
    result = subprocess.check_output(command, text=True, timeout=30)
    for line in result.splitlines():
        ident, _, state = line.partition("|")
        if ident in status and state.strip():
            status[ident] = state.split()[0]
    return status


def wait_for(ids: list[str], stage: str, deadline: Deadline) -> None:
    previous = {}
    while True:
        deadline.remaining()
        try:
            current = allocation_state(ids)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            print(f"{stage} accounting lookup will be retried: {exc}", flush=True)
        else:
            if current != previous:
                print(f"{stage} Slurm states {current}", flush=True)
                previous = current
            if all(state in ALL_TERMINAL for state in current.values()):
                if any(state != "COMPLETED" for state in current.values()):
                    raise RuntimeError(f"{stage} allocations need review: {current}")
                return
        deadline.wait()


def submit(
    campaign: Path, stage: str, block: int, part: int, count: int, selection: Path,
    deadline: Deadline,
) -> str:
    command = [str(SUBMIT), str(campaign), stage, str(block), str(part), str(count)]
    if stage == "confirm":
        command.append(str(selection))
    while True:
        deadline.remaining()
        try:
            result = subprocess.run(
                command, text=True, capture_output=True, timeout=120, check=False,
            )
        except subprocess.TimeoutExpired:
            print("submission command timed out; reconciling the stored receipt", flush=True)
            deadline.wait()
            continue
        if result.stdout:
            print(result.stdout, end="", flush=True)
        if result.stderr:
            print(result.stderr, end="", flush=True)
        if result.returncode in (75, 76):
            deadline.wait()
            continue
        result.check_returncode()
        match = re.search(r"(?m)^job=(\d+)$", result.stdout)
        if not match:
            raise RuntimeError(f"missing Slurm job ID from {command}")
        return match.group(1)


def stage(args: argparse.Namespace, name: str, count: int, deadline: Deadline) -> None:
    ids, allocations = [], []
    for block in range(1, BLOCKS[name] + 1):
        for part in range(1, count + 1):
            ident = submit(args.campaign, name, block, part, count, args.selection, deadline)
            ids.append(ident)
            allocations.append(args.campaign / name / f"block-{block}" / f"partition-{part}")
    wait_for(ids, name, deadline)
    for allocation in allocations:
        status = read_json(allocation / "allocation-status.json")
        if not status["timing_valid"] or not status["runtime_passed"]:
            raise RuntimeError(f"{name} has invalid measurements: {allocation}")
        if not read_json(allocation / "correctness.json")["gates"]:
            raise RuntimeError(f"{name} has no calibrated correctness records: {allocation}")


def drive(args: argparse.Namespace, deadline: Deadline) -> None:
    wait_for([args.smoke_job], "native smoke", deadline)
    print("native smoke complete; checking native render and completion evidence", flush=True)
    if not args.campaign.exists():
        run(
            sys.executable, RUNNER, "prepare", "--campaign", args.campaign,
            "--preflight", args.smoke / "preflight.json", "--corpus", args.corpus,
            "--native-smoke", args.smoke / "smoke",
        )
    stage(args, "screen", 1, deadline)
    if not args.selection.exists():
        run(*TOOL, "select", "--size", "70b", "--root", args.campaign / "screen",
            "--out", args.selection)
    selection = read_json(args.selection)
    if not selection["complete"]:
        raise RuntimeError("screen did not produce a complete selection")
    print(f"screen selections {selection['selected']}", flush=True)
    projection = args.campaign / "confirmation-projection.json"
    if not projection.exists():
        run(sys.executable, RUNNER, "project", "--campaign", args.campaign,
            "--selection", args.selection, "--output", projection)
    parts = read_json(projection)["recommended_partitions"]
    if not isinstance(parts, int) or parts < 1:
        raise RuntimeError("projection did not fit the allocation wall-time budget")
    print(f"confirmation uses {parts} allocations per independent block", flush=True)
    stage(args, "confirm", parts, deadline)
    report = args.campaign / "confirmation-report.json"
    if not report.exists():
        run(*TOOL, "report", "--size", "70b", "--root", args.campaign / "confirm",
            "--selection", args.selection, "--out", report)
    complete = read_json(report)["complete"]
    if not (args.archive / "archive-sha256.json").is_file():
        command = [
            sys.executable, HERE / "archive.py", "--smoke", args.smoke,
            "--campaign", args.campaign, "--archive", args.archive, "--shareable", args.shareable,
        ]
        for path in args.source:
            command.extend(["--source", path])
        for path in args.failed_smoke:
            command.extend(["--failed-smoke", path])
        run(*command)
    print(f"confirmation report complete={complete} archive={args.archive}", flush=True)
    if not complete:
        raise RuntimeError("confirmation report lists incomplete or rejected comparisons")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("smoke", "corpus", "campaign", "archive", "shareable"):
        parser.add_argument(f"--{key}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--source", action="append", default=[], type=Path)
    parser.add_argument("--failed-smoke", action="append", default=[], type=Path)
    parser.add_argument("--smoke-job", required=True)
    parser.add_argument("--wait-hours", type=float, default=48)
    parser.add_argument("--poll-seconds", type=float, default=60)
    parser.add_argument("--follow", action="store_true", help="resume after each queue wait window")
    args = parser.parse_args()
    if not args.smoke_job.isdigit() or not (0 < args.poll_seconds <= 60 and args.wait_hours > 0):
        raise ValueError("provide a numeric smoke job, positive wait, and poll of up to 60 seconds")
    args.selection = args.campaign / "selection.json"
    with args.campaign.with_suffix(".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                drive(args, Deadline(args.wait_hours, args.poll_seconds))
                return
            except WaitWindowExpired:
                if not args.follow:
                    raise
                print("wait window ended; resuming from existing launch receipts", flush=True)


if __name__ == "__main__":
    main()
