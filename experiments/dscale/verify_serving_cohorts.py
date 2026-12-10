"""Verify a serving receipt's cohort hashes against its immutable study archive."""

import argparse
import json
from pathlib import Path

from profile_audit import WORKLOADS, sha256


def verify(receipt, manifest, expected_manifest_sha256, model, stage):
    manifest_sha = sha256(manifest)
    if manifest_sha != expected_manifest_sha256:
        raise ValueError("cohort archive manifest differs from certified digest")
    scopes = ("all",) if stage == "development" else ("all", "reference_stable")
    expected = {
        f"{model}-{scope}-{workload}-cohorts.jsonl" for scope in scopes for workload in WORKLOADS
    }
    observed = json.loads(receipt.read_text())[f"{stage}_cohort_sha256"]
    if observed.keys() != expected:
        raise ValueError("serving receipt does not contain the full expected cohort set")
    folder = "freeze" if stage == "development" else "evaluate"
    wanted = {f"{folder}/{name}": observed[name] for name in expected}
    found = {}
    for line in manifest.read_text().splitlines():
        digest, filename = line.split("  ", 1)
        relative = filename.removeprefix("./")
        if relative in wanted:
            if relative in found:
                raise ValueError(f"duplicate cohort in archive manifest: {relative}")
            found[relative] = digest
    if found != wanted:
        raise ValueError("serving receipt cohort hashes differ from immutable archive")
    return {
        "model": model,
        "stage": stage,
        "receipt_sha256": sha256(receipt),
        "archive_manifest_path": str(manifest),
        "archive_manifest_sha256": manifest_sha,
        "verified_cohorts": dict(sorted(found.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("4b", "8b"))
    parser.add_argument("stage", choices=("development", "confirmation"))
    parser.add_argument("receipt", type=Path)
    parser.add_argument("archive_manifest", type=Path)
    parser.add_argument("archive_manifest_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = verify(
        args.receipt, args.archive_manifest, args.archive_manifest_sha256, args.model, args.stage
    )
    with args.output.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
