"""Preserve raw 70B paired runs on Clariden and produce an aggregate-only archive."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from apertus_bench.workloads import file_sha256

ACCOUNTING_FIELDS = (
    "JobIDRaw", "JobName", "Account", "Partition", "State", "ExitCode", "ElapsedRaw",
    "AllocTRES", "NodeList", "Start", "End",
)
TERMINAL = {
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
}
SHAREABLE = {
    "allocation-status.json", "admitted-smoke.json", "artifact-manifest.json", "cleanup.json",
    "candidate-heads.json", "matched-report.json", "training-receipt.json",
    "client-command.json", "confirmation-projection.json", "confirmation-projection-inputs.json",
    "confirmation-report.json",
    "correctness.json", "correctness-protocol.yaml", "corpus-manifest.json", "environment.toml",
    "interrupted-attempt.json", "job.sh", "launch.txt", "matrix.json", "metadata.json",
    "preflight.json", "submission-tag.txt",
    "provenance.json", "runtime-recheck.json", "selection.json", "slurm.txt", "summary.json",
    "timing.json",
}


def write_json(path: Path, value: object) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def jobs(roots: list[Path]) -> list[str]:
    ids = []
    for root in roots:
        for path in sorted((root / "launch").rglob("launch.txt")):
            found = re.findall(r"(?m)^job=(\d+)(?:;[^\n]+)?$", path.read_text())
            if len(found) != 1:
                raise ValueError(f"missing or duplicate Slurm ID in {path}")
            ids.extend(found)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("expected distinct Slurm jobs from the campaign")
    return ids


def accounting(ids: list[str]) -> dict:
    command = [
        "sacct", "-X", "--noheader", "--parsable2", "--jobs", ",".join(ids),
        "--format", ",".join(ACCOUNTING_FIELDS),
    ]
    rows = {}
    for line in subprocess.check_output(command, text=True).splitlines():
        record = dict(zip(ACCOUNTING_FIELDS, line.split("|"), strict=True))
        ident = record["JobIDRaw"]
        state = record["State"].split()[0]
        if ident in rows or state not in TERMINAL:
            raise ValueError(f"job {ident} has ambiguous or active accounting state {state}")
        gpu = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", record["AllocTRES"])
        gpu_count = int(gpu.group(1)) if gpu else 0
        elapsed_seconds = int(record["ElapsedRaw"])
        if elapsed_seconds and gpu_count != 4:
            raise ValueError(f"job {ident} allocated {gpu_count} GPUs, expected four")
        rows[ident] = {
            **record,
            "gpu_count": gpu_count,
            "allocated_gpu_seconds": gpu_count * elapsed_seconds,
            "allocated_gpu_hours": gpu_count * elapsed_seconds / 3600,
        }
    if set(rows) != set(ids):
        raise ValueError(f"accounting unavailable for {sorted(set(ids) - set(rows))}")
    return {
        "sacct_argv": command,
        "jobs": [rows[ident] for ident in ids],
        "allocated_gpu_hours": sum(row["allocated_gpu_seconds"] for row in rows.values()) / 3600,
    }


def archive_raw(root: Path, out: Path) -> None:
    def exclude(path: str, names: list[str]) -> list[str]:
        return ["cache"] if Path(path) == root and "cache" in names else []

    shutil.copytree(root, out, ignore=exclude)
    for path in out.rglob("artifact-manifest.json"):
        if "interrupted" in path.relative_to(out).parts:
            # Slurm may have stopped the writer partway through a file. The
            # raw archive manifest records the bytes that actually survived.
            continue
        manifest = json.loads(path.read_text())
        for name, digest in manifest.items():
            if file_sha256(path.parent / name) != digest:
                raise ValueError(f"artifact checksum mismatch in {path.parent}: {name}")


def archive_shareable(root: Path, out: Path) -> None:
    for path in root.rglob("*"):
        if path.name not in SHAREABLE or not path.is_file():
            continue
        relative = path.relative_to(root)
        if "cache" in relative.parts:
            continue
        if relative.parts[0] == "interrupted" and path.name != "interrupted-attempt.json":
            continue
        dest = out / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    for path in root.rglob("status.json"):
        relative = path.relative_to(root)
        if "cache" in relative.parts or "interrupted" in relative.parts:
            continue
        dest = out / relative
        status = json.loads(path.read_text())
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_json(dest, {key: value for key, value in status.items() if key != "error"})
    for path in root.rglob("native-smoke.json"):
        relative = path.relative_to(root)
        if "cache" in relative.parts or "interrupted" in relative.parts:
            continue
        dest = out / relative
        smoke = json.loads(path.read_text())
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            dest,
            {
                "checks": smoke["checks"],
                "mode_checks": {mode: data["checks"] for mode, data in smoke["modes"].items()},
            },
        )


def manifest(path: Path) -> None:
    files = sorted(item for item in path.rglob("*") if item.is_file())
    hashes = {str(item.relative_to(path)): file_sha256(item) for item in files}
    write_json(path / "archive-sha256.json", hashes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--failed-smoke", action="append", default=[], type=Path)
    parser.add_argument("--campaign", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--archive", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--shareable", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--source", action="append", type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    sources = args.source or []
    roots = [
        (args.smoke, "smoke"), (args.campaign, "campaign"),
        *((path.resolve(), f"failed-smoke-{i}") for i, path in enumerate(args.failed_smoke, 1)),
    ]
    if args.shareable.is_relative_to(args.archive) or args.archive.is_relative_to(args.shareable):
        raise ValueError("raw and shareable archives must have separate paths")
    for out in (args.archive, args.shareable):
        if out.exists():
            raise FileExistsError(out)
        if any(out.is_relative_to(root) for root, _ in roots):
            raise ValueError("archive path must be outside the result tree")
    if len(set(path.name for path in sources)) != len(sources):
        raise ValueError("source archives must have distinct file names")
    usage = accounting(jobs([root for root, _ in roots]))
    args.archive.mkdir(mode=0o700)
    args.shareable.mkdir(mode=0o700)
    for root, name in roots:
        raw = args.archive / name
        archive_raw(root, raw)
        archive_shareable(raw, args.shareable / name)
    for path in sources:
        shutil.copy2(path, args.archive / path.name)
    for out in (args.archive, args.shareable):
        write_json(out / "slurm-accounting.json", usage)
    manifest(args.archive)
    raw_manifest = args.archive / "archive-sha256.json"
    shutil.copy2(raw_manifest, args.shareable / "raw-archive-sha256.json")
    write_json(
        args.shareable / "raw-archive-receipt.json",
        {
            "path": str(args.archive),
            "manifest": str(raw_manifest),
            "sha256": file_sha256(raw_manifest),
        },
    )
    manifest(args.shareable)
    print(f"archived {len(usage['jobs'])} jobs and {usage['allocated_gpu_hours']:.3f} GPU-hours")


if __name__ == "__main__":
    main()
