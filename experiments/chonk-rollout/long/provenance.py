"""Record the identity and exact inputs of a matched Chonk deployment."""

import argparse
import json
from pathlib import Path

from masked_round import sha256


def record(run, arm, target, drafter, depth, pool_bytes):
    out = run / arm
    launch = dict(line.split("=", 1) for line in (run / "launch.txt").read_text().splitlines())
    target_hash = sha256(run / "target.sha256")
    smoke = run / "long-smoke-job.txt"
    return dict(
        **launch,
        deployment_id=f"{launch['job']}-{arm}",
        block=(run / "long-block.txt").read_text().strip(),
        smoke_job=smoke.read_text().strip() if smoke.exists() else None,
        arm=arm,
        backend=arm.split("-", 1)[0],
        configured_depth=depth,
        pool_bytes_per_rank=pool_bytes,
        target_model=str(target),
        target_revision=target_hash,
        target_manifest_sha256=target_hash,
        target_tensor_parallel_size=1,
        drafter_model=str(drafter),
        drafter_manifest_sha256=sha256(run / "drafter.sha256"),
        image_sha256=(run / "image.sha256").read_text().split()[0],
        overlay_manifest_sha256=sha256(out / "patched-overlay/SHA256SUMS"),
        serve_command_sha256=sha256(out / "serve-command.sh"),
        corpus_sha256=sha256(run / "prompts.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("arm")
    parser.add_argument("target", type=Path)
    parser.add_argument("drafter", type=Path)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--pool-bytes", type=int, required=True)
    args = parser.parse_args()
    result = record(args.run, args.arm, args.target, args.drafter, args.depth, args.pool_bytes)
    print(json.dumps(result, indent=2, allow_nan=False))
