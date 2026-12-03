"""Build a shareable 8B campaign mirror from the completed Clariden job records."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

CONTROL_FILES = {
    "accounting.tsv", "benchmark-revision.txt", "exit-code.txt", "gpu-hours.json",
    "projection.json", "recovery-revision.txt", "report.json", "revision.txt",
    "selected-attempts.json", "selection.json", "smoke-job-id.txt",
}  # fmt: skip
JOB_FILES = {
    "SHA256SUMS", "account-update.txt", "batch.txt", "block-status.json", "correctness.json",
    "environment.toml", "job-id.txt", "jobs.tsv", "launch.json", "matrix.json", "mode-check.json",
    "prior-accounting.tsv", "ready.json", "runtime-verified.json", "selection.json",
    "slurm-command.txt", "smoke.json", "stream-check.json", "submit-command.txt",
    "teardown.json", "timing.json",
}  # fmt: skip
CELL_FILES = {
    "metadata.json", "metrics_after.prom", "metrics_before.prom", "metrics_timeseries.jsonl",
    "requests.jsonl", "summary.json", "warmup.jsonl",
}  # fmt: skip
ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "SUSPENDED"}
JOB_ID = re.compile(r"([0-9]+)(?:;[a-zA-Z0-9_-]+)?")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def allowed_file(relative: Path) -> bool:
    category, filename = relative.parts[0], relative.name
    if len(relative.parts) == 1:
        return filename in {"runtime.json", "environment.toml", "chat_template.jinja"}
    if category in {"patches", "overlays"}:
        return relative.suffix == {"patches": ".patch", "overlays": ".py"}[category]
    if category == "heads":
        return filename == "config.json"
    if category == "corpus":
        return relative == Path("corpus/corpus-manifest.json")
    if category.startswith("controller"):
        return filename in CONTROL_FILES or filename.endswith(("-accounting.tsv", "-states.tsv"))
    if category in {"screen", "confirm"} or category.startswith("smoke"):
        return (
            ("cells" in relative.parts and filename in CELL_FILES)
            or filename in JOB_FILES
            or (filename.startswith("partition-update-") and relative.suffix == ".txt")
        )
    return False


def files_for_archive(root: Path) -> Iterator[Path]:
    for directory, subdirs, files in os.walk(root):
        subdirs[:] = [name for name in sorted(subdirs) if name not in {"cache", "correctness-raw"}]
        for filename in sorted(files):
            path = Path(directory) / filename
            if allowed_file(path.relative_to(root)) and not path.is_symlink():
                yield path


def check_sanitized_rows(source: Path) -> None:
    private_fields = {"output", "final_output", "reasoning_output", "stream_events"}
    with source.open() as stream:
        for idx, line in enumerate(stream, start=1):
            row = json.loads(line)
            error = row.get("error")
            permitted_error = (
                error is None
                or error == "stream completed without usage; token throughput unavailable"
                or re.fullmatch(r"HTTP [0-9]{3}|[A-Za-z_][A-Za-z_0-9]*", error)
            )
            if any(row.get(field) is not None for field in private_fields) or not permitted_error:
                raise ValueError(
                    f"request row contains private or unchecked fields: {source}:{idx}"
                )


def accounting(root: Path) -> list[dict]:
    locations = {}
    for path in files_for_archive(root):
        if path.name != "job-id.txt":
            continue
        match = JOB_ID.fullmatch(path.read_text().strip())
        if match is None:
            raise ValueError(f"invalid Slurm receipt: {path}")
        locations[match[1]] = str(path.parent.relative_to(root))
    if not locations:
        raise ValueError("no campaign job receipts")
    raw = subprocess.check_output(
        [
            "sacct",
            "-X",
            "-P",
            "-j",
            ",".join(sorted(locations)),
            "--format",
            "JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,NodeList,Account,Partition,Start,End",
        ],
        text=True,
    )
    records = []
    for row in csv.DictReader(io.StringIO(raw), delimiter="|"):
        identifier = row["JobIDRaw"]
        if identifier not in locations:
            continue
        if row["State"].partition(" ")[0] in ACTIVE:
            raise ValueError(f"campaign job {identifier} remains active: {row['State']}")
        gpu = re.search(r"\bgres/gpu=(\d+)(?:,|$)", row["AllocTRES"])
        count = int(gpu[1]) if gpu else 0
        records.append(
            {
                **row,
                "relative_raw_path": locations.pop(identifier),
                "allocated_gpus": count,
                "allocated_gpu_hours": count * int(row["ElapsedRaw"]) / 3600,
            }
        )
    if locations:
        raise ValueError(f"missing Slurm accounting for jobs {', '.join(sorted(locations))}")
    return sorted(records, key=lambda row: int(row["JobIDRaw"]))


def mirror(root: Path, out: Path) -> None:
    if out.is_relative_to(root):
        raise ValueError("the mirror directory must be outside the raw campaign directory")
    jobs = accounting(root)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    mirrored = []
    counts = {}
    for source in files_for_archive(root):
        relative = source.relative_to(root)
        if source.name in {"requests.jsonl", "warmup.jsonl"}:
            check_sanitized_rows(source)
        compress = source.suffix in {".jsonl", ".prom"}
        if compress:
            relative = relative.with_suffix(relative.suffix + ".gz")
        dest = out / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if compress:
            with (
                source.open("rb") as data,
                dest.open("xb") as output,
                gzip.GzipFile(
                    filename="", fileobj=output, mode="wb", mtime=0, compresslevel=3
                ) as compressed,
            ):
                shutil.copyfileobj(data, compressed)
        else:
            shutil.copy2(source, dest)
        mirrored.append(relative)
        if dest.name == "summary.json" and "cells" in relative.parts:
            stage = relative.parts[0]
            counts[stage] = counts.get(stage, 0) + 1
    receipt = {
        "clariden_raw_campaign": str(root),
        "runtime_manifest": "runtime.json",
        "corpus_manifest": "corpus/corpus-manifest.json",
        "raw_sha256_manifests": [str(p) for p in mirrored if p.name == "SHA256SUMS"],
        "shareable_sha256_manifest": "SHAREABLE-SHA256SUMS",
        "deployment_launch_artifacts": [str(p) for p in mirrored if p.name == "launch.json"],
        "analysis_artifacts": [
            str(p)
            for p in mirrored
            if p.name in {"selection.json", "projection.json", "report.json"}
        ],
        "sanitized_cells": counts,
        "allocated_gpu_hours_including_failed_jobs": sum(
            row["allocated_gpu_hours"] for row in jobs
        ),
        "slurm_jobs": jobs,
    }
    path = out / "archive-receipt.json"
    with path.open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    mirrored.append(path.relative_to(out))
    with (out / "SHAREABLE-SHA256SUMS").open("x") as stream:
        for relative in sorted(mirrored):
            stream.write(f"{sha256(out / relative)}  {relative}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    mirror(args.raw.resolve(strict=True), args.out.resolve())


if __name__ == "__main__":
    main()
