"""Inventory committed release payloads for one already-frozen checkpoint."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from stage_manifest import ROOT

PATCHES = (
    "image-token", "eagle3-aux-layers", "eagle-mrv2-inner", "dspark-mrv2-inner",
    "dspark-anchor-layout",
)


def git(*arguments):
    return subprocess.check_output(["git", *arguments], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", choices=["8b-off", "8b-on", "70b-off"])
    args = parser.parse_args()
    release = Path("release/dspark")
    head_dir = release / args.head
    checkpoints = json.loads(git("show", f"HEAD:{release}/checkpoints.json"))
    head = checkpoints[args.head]
    tracked = git("ls-tree", "-r", "--name-only", "HEAD", "--", str(head_dir)).decode().splitlines()
    sources = {
        str(Path(name).relative_to(head_dir)): name
        for name in tracked if name != f"{head_dir}/MANIFEST.json"
    }
    required = {"README.md", "PROVENANCE.md", "config.json", "training_state.json",
                "val_metrics.json"}
    if not required.issubset(sources):
        raise ValueError(f"missing committed head files: {required - sources.keys()}")
    for name in ("LICENSE.txt", "USAGE_POLICY.pdf", "PRIVACY_POLICY.pdf"):
        sources[name] = f"{release}/terms/{name}"
    sources[".dockerignore"] = "serving/release/.dockerignore"
    for name in ("serving/release/Dockerfile", "serving/release/serve-dspark.sh"):
        sources[name] = name
    for patch in PATCHES:
        name = f"serving/patches/vllm-apertus-{patch}.patch"
        sources[name] = name
    if args.head == "70b-off":
        ledger = "docs/release/dspark-70b-training-accounting.csv"
        sources["benchmark/training-gpu-hours.csv"] = ledger

    entries = []
    for name, path in sorted(sources.items()):
        data = git("show", f"HEAD:{path}")
        entries.append({"path": name, "source": f"repo:{path}",
                        "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    config = next(e for e in entries if e["path"] == "config.json")
    if config["sha256"] != head["sha256"]["config.json"]:
        raise ValueError("committed config disagrees with frozen checkpoint")
    entries.append({"path": "model.safetensors",
                    "source": f"clariden:{head['checkpoint_dir']}/model.safetensors",
                    "sha256": head["sha256"]["model.safetensors"]})
    manifest = {"repo_id": head["repo_id"], "target": head["target"],
                "target_revision": head["target_revision"],
                "checkpoint_sha256": head["checkpoint_sha256"], "files": entries}
    (ROOT / head_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
