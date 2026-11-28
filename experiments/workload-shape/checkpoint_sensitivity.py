"""Matched EAGLE epoch-3 and epoch-10 cells at fixed target and sampling policy."""

import argparse
import json
import subprocess
from pathlib import Path

SOURCE = "results/8b/sweeps/eagle-e10-20261020T164330Z"


def read(revision, cell, name):
    obj = f"{revision}:{SOURCE}/{cell}/{name}.json"
    return json.loads(subprocess.check_output(["git", "show", obj]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", default="f83b0af1")
    args = parser.parse_args()
    rows = []
    for workload in ("opb", "chat", "summarization"):
        for c in (1, 8, 32, 128):
            cells = [f"eagle-e{epoch}-k7/{workload}/{workload}/c{c}" for epoch in (3, 10)]
            metadata = [read(args.revision, cell, "metadata") for cell in cells]
            summaries = [read(args.revision, cell, "summary") for cell in cells]
            a, b = metadata
            for key in ("prompt_ids", "cell", "workload_file_sha256"):
                if a[key] != b[key]:
                    raise ValueError(f"unpaired {key} at {cells}")
            for key in ("engine", "target_model", "target_revision", "target_tensor_parallel_size"):
                if a["extra"][key] != b["extra"][key]:
                    raise ValueError(f"different {key} at {cells}")
            if any(s["requests"]["failed"] for s in summaries):
                raise ValueError(f"failed requests at {cells}")
            hashes = [md["extra"]["checkpoint_sha256"] for md in metadata]
            if hashes[0] == hashes[1]:
                raise ValueError("drafter identity collision")
            rows.append(
                dict(
                    workload=workload,
                    concurrency=c,
                    epoch3_sha256=hashes[0],
                    epoch10_sha256=hashes[1],
                    target_revision=a["extra"]["target_revision"],
                    generation=a["cell"]["generation"],
                    cells=cells,
                    acceptance_length=[
                        s["speculative_decoding"]["mean_acceptance_length"] for s in summaries
                    ],
                )
            )
    args.output.write_text(
        json.dumps({"source": SOURCE, "revision": args.revision, "pairs": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
