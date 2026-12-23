"""Build an allowlisted export on the compute node. Keep traces and logs private."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
from pathlib import Path

FILES = {
    "job-id.txt",
    "submit-command.txt",
    "time-adjustment.txt",
    "runtime-verified.json",
    "environment.toml",
    "parsers.json",
    "smoke.json",
    "checks.json",
    "diagnostics.json",
    "launch.json",
    "ready.json",
    "teardown.json",
    "selection.json",
    "matrix.json",
    "correctness.json",
    "corpus.json",
    "metadata.json",
    "summary.json",
    "settings.json",
    "complete.json",
    "elapsed.json",
    "metrics.json",
    "metrics_before.prom",
    "metrics_after.prom",
    "metrics_timeseries.jsonl",
    "outcomes.json",
    "outcomes.jsonl",
    "requests.jsonl",
    "bundle.json",
    "prepare-command.json",
    "score-command.json",
    "official-command.json",
    "merge-command.json",
}
FIELDS = {
    "id",
    "kind",
    "seconds",
    "status",
    "error",
    "finish",
    "calls",
    "malformed",
    "unparsed_marker",
    "prompt_tokens",
    "completion_tokens",
    "reasoning",
    "category",
    "success",
    "ttft_ms",
    "tpot_ms",
    "e2e_ms",
    "output_sha256",
    "required",
    "function_ok",
    "argument_ok",
    "checker_error",
    "correct",
    "credited",
    "error_type",
    "missing",
}


def check(row):
    if row.keys() - FIELDS:
        raise ValueError("unrecognized measurement fields")
    for key, value in row.items():
        if value is None or isinstance(value, (int, float)):
            continue
        if (
            key
            in {
                "checker_error",
                "error_type",
                "error",
                "kind",
                "category",
                "finish",
                "id",
                "output_sha256",
            }
            and isinstance(value, str)
            and re.fullmatch(r"[a-zA-Z0-9._:/-]{1,128}", value)
        ):
            continue
        raise ValueError(f"unrecognized value in {key}")


def records(folder):
    for here, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in {"cache", ".file_locks"})
        for name in sorted(files):
            path = Path(here) / name
            if not path.is_symlink():
                yield path


def export(folder):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("archive inside an allocation")
    dest = folder.parent / (folder.name + ".tar.gz")
    temp = dest.with_suffix(".partial")
    if dest.exists():
        raise FileExistsError(dest)
    with (
        tarfile.open(temp, "x:gz", compresslevel=3) as archive,
        (folder / "SHA256SUMS").open("x") as sums,
    ):
        for path in records(folder):
            relative = path.relative_to(folder)
            if path.name in ("SHA256SUMS", "job.out"):
                continue
            with path.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            print(sha, "", relative, file=sums)
            if path.name not in FILES or set(relative.parts) & {"score", "result"}:
                continue
            if path.name in ("requests.jsonl", "outcomes.jsonl", "outcomes.json"):
                with path.open() as stream:
                    for row in (
                        json.load(stream) if path.suffix == ".json" else map(json.loads, stream)
                    ):
                        check(row)
            archive.add(path, arcname=folder.name + "/" + str(relative), recursive=False)
        sums.flush()
        archive.add(folder / "SHA256SUMS", arcname=folder.name + "/SHA256SUMS")
    temp.rename(dest)


def accounting(root):
    jobs = {}
    for receipt in root.glob("*/job-id.txt"):
        job = receipt.read_text().strip().partition(";")[0]
        if not job.isdigit() or job in jobs:
            raise ValueError(receipt)
        jobs[job] = receipt.parent.name
    if not jobs:
        raise ValueError("missing job receipts")
    fields = (
        "JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,NodeList,Account,Partition,Submit,Start,End"
    )
    data = subprocess.check_output(
        ["sacct", "-XP", "-j", ",".join(jobs), "-o", fields],
        env={**os.environ, "SLURM_TIME_FORMAT": "standard"},
        text=True,
    )
    costs = []
    for row in csv.DictReader(io.StringIO(data), delimiter="|"):
        if row["State"].split()[0] not in {
            "COMPLETED",
            "FAILED",
            "CANCELLED",
            "PREEMPTED",
            "OUT_OF_MEMORY",
            "TIMEOUT",
            "NODE_FAIL",
            "BOOT_FAIL",
        }:
            raise ValueError(f"not terminal: {row['JobIDRaw']}")
        n = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", row["AllocTRES"])
        if not n and int(row["ElapsedRaw"]):
            raise ValueError("missing GPU allocation")
        costs.append(
            dict(
                **row,
                attempt=jobs.pop(row["JobIDRaw"]),
                gpu_hours=(int(n[1]) if n else 0) * int(row["ElapsedRaw"]) / 3600,
            )
        )
    if jobs:
        raise ValueError(f"missing accounting: {jobs}")
    return dict(jobs=costs, total_gpu_hours=sum(r["gpu_hours"] for r in costs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--accounting", action="store_true")
    args = parser.parse_args()
    if args.accounting:
        print(json.dumps(accounting(args.folder), indent=2))
    else:
        export(args.folder)
