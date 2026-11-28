"""Verify the original sweep, preserve raw logs on store and export only latency data."""

import argparse
import csv
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

METRICS = ("ttft_ms", "tpot_ms", "e2e_ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("sweeps", type=Path)
    parser.add_argument("output", type=Path, help="fresh private directory on durable storage")
    args = parser.parse_args()
    expected = {}
    for line in args.manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name.endswith("/requests.jsonl"):
            expected[name] = digest
    if len(expected) != 63:
        raise ValueError(f"expected 63 request logs, found {len(expected)}")
    args.output.mkdir(mode=0o700)
    archive = args.output / "requests.tar.gz"
    with tarfile.open(archive, "x:gz") as tar:
        for name in sorted(expected):
            tar.add(args.sweeps / name, name, recursive=False)
    with (
        tarfile.open(archive, "r|gz") as tar,
        gzip.open(args.output / "latencies.csv.gz", "wt", newline="") as file,
    ):
        table = csv.writer(file)
        table.writerow(["arm", "concurrency", "success", *METRICS])
        for member in tar:
            src = tar.extractfile(member)
            hasher = hashlib.sha256()
            path = Path(member.name)
            for line in src:
                hasher.update(line)
                row = json.loads(line)
                table.writerow(
                    [
                        path.parts[1],
                        int(path.parent.name[1:]),
                        int(row["success"]),
                        *(row[key] for key in METRICS),
                    ]
                )
            if hasher.hexdigest() != expected.pop(member.name):
                raise ValueError(f"archived bytes do not match original checksum for {member.name}")
    if expected:
        raise ValueError(f"missing archived logs: {list(expected)}")
    hashes = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
        for path in (archive, args.output / "latencies.csv.gz")
    ]
    (args.output / "SHA256SUMS").write_text("\n".join(hashes) + "\n")


if __name__ == "__main__":
    main()
