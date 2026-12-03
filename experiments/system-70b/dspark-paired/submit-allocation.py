"""Submit one paired allocation and retain recoverable scheduler receipts."""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

JOB_ID = re.compile(r"(?m)^(\d+)(?:;[^\n]+)?$")
TEMPFAIL = 75
RECONCILE = 76


def receipt_id(text: str) -> str | None:
    matched = JOB_ID.search(text.strip())
    return matched.group(1) if matched else None


def can_retry(stderr: str) -> bool:
    expected = ("submitjob", "job submit limit", "maxsubmit", "submission limit")
    text = stderr.lower()
    return "qos" in text and any(reason in text for reason in expected)


def reconcile(tag: str, since: str) -> str | None:
    accepted = set()
    active = subprocess.check_output(
        ["squeue", "--me", "--noheader", "--format=%i|%k"], text=True, timeout=30,
    )
    for row in active.splitlines():
        ident, _, comment = row.partition("|")
        if comment == tag and ident.isdigit():
            accepted.add(ident)
    history = subprocess.check_output(
        [
            "sacct", "-X", "--noheader", "--parsable2", "--user", os.environ["USER"],
            "--starttime", since, "--format", "JobIDRaw,Comment,SubmitLine",
        ],
        text=True, timeout=30,
    )
    for row in history.splitlines():
        ident, comment, command = row.split("|", 2)
        if ident.isdigit() and (tag == comment or tag in command.split()):
            accepted.add(ident)
    if len(accepted) > 1:
        raise ValueError(f"multiple Slurm jobs with launch tag {tag}: {sorted(accepted)}")
    return next(iter(accepted), None)


def record(launch: Path, ident: str) -> None:
    with (launch / "launch.txt").open("a") as handle:
        handle.write(f"job={ident}\n")
    print(f"job={ident}", flush=True)


def check_scheduler(tag: str, since: str) -> str | None:
    try:
        return reconcile(tag, since)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        print(f"scheduler receipt lookup will be retried for {tag}: {exc}", flush=True)
        raise SystemExit(RECONCILE) from exc


def submit(launch: Path, output: Path) -> None:
    launch_info = (launch / "launch.txt").read_text()
    if found := re.search(r"(?m)^job=(\d+)$", launch_info):
        print(f"job={found.group(1)}", flush=True)
        return
    attempts = sorted(path for path in launch.glob("submission-[0-9]*") if path.is_dir())
    tag_file = launch / "submission-tag.txt"
    if not tag_file.exists():
        if attempts:
            raise ValueError(f"refusing to replace an existing submission tag in {launch}")
        tag_file.write_text(f"dspark-paired-70b-{secrets.token_hex(10)}\n")
    tag = tag_file.read_text().strip()
    if not re.fullmatch(r"dspark-paired-70b-[0-9a-f]{20}", tag):
        raise ValueError(f"invalid submission tag in {tag_file}")
    if attempts:
        since = (launch / "submission-start.txt").read_text().strip()
        for attempt in attempts:
            stdout = attempt / "stdout"
            if stdout.is_file() and (ident := receipt_id(stdout.read_text())):
                record(launch, ident)
                return
        if ident := check_scheduler(tag, since):
            record(launch, ident)
            return
        previous = attempts[-1]
        if not (previous / "stderr").is_file() or not can_retry(
            (previous / "stderr").read_text()
        ):
            if time.time() - previous.stat().st_mtime < 180:
                print(f"waiting for the scheduler receipt for {tag}", flush=True)
                raise SystemExit(RECONCILE)
            raise RuntimeError(
                f"submission outcome unconfirmed for {tag}. Receipts are in {previous}"
            )
    if output.exists():
        raise FileExistsError(f"result path already exists: {output}")
    if not attempts:
        since = (datetime.now() - timedelta(minutes=2)).isoformat(timespec="seconds")
        (launch / "submission-start.txt").write_text(since + "\n")
    attempt = launch / f"submission-{len(attempts) + 1:04d}"
    attempt.mkdir()
    command = ["sbatch", "--parsable", "--comment", tag, str(launch / "job.sh")]
    (attempt / "argv.json").write_text(json.dumps(command, indent=2) + "\n")
    try:
        with (attempt / "stdout").open("wb") as stdout, (attempt / "stderr").open("wb") as stderr:
            result = subprocess.run(command, stdout=stdout, stderr=stderr, check=False, timeout=60)
    except subprocess.TimeoutExpired as exc:
        print(f"Slurm submit timed out. The receipt is available for {tag}", flush=True)
        raise SystemExit(RECONCILE) from exc
    (attempt / "returncode").write_text(str(result.returncode) + "\n")
    if result.returncode == 0:
        ident = receipt_id((attempt / "stdout").read_text())
        if ident:
            record(launch, ident)
            return
    message = (attempt / "stderr").read_text().strip()
    if can_retry(message):
        print(f"temporary submission limit for {tag}: {message}", flush=True)
        raise SystemExit(TEMPFAIL)
    if ident := check_scheduler(tag, since):
        record(launch, ident)
        return
    raise RuntimeError(f"submission outcome requires review: {attempt}: {message}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    submit(args.launch.resolve(), args.output.resolve())
