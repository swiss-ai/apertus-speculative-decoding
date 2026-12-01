"""Check a private, immutable Hub revision using a reader account."""

import argparse
import json
import re
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from stage_manifest import ROOT, file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", choices=["8b-off", "8b-on", "70b-off"])
    parser.add_argument("revision", help="private upload commit SHA")
    parser.add_argument("uploader", help="Hub username that made the upload")
    parser.add_argument("destination", type=Path, help="new, empty download directory")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("provide the entire upload commit SHA")
    release = ROOT / "release/dspark"
    head = json.loads((release / "checkpoints.json").read_text())[args.head]
    files = json.loads((release / args.head / "MANIFEST.json").read_text())["files"]
    expected = {entry["path"]: entry["sha256"] for entry in files}
    for name, digest in head["sha256"].items():
        if expected.get(name) != digest:
            raise ValueError(f"staging manifest disagrees with frozen identity: {name}")
    api = HfApi()
    reviewer = api.whoami()["name"]
    if reviewer.casefold() == args.uploader.casefold():
        parser.error("use a different account to test non-uploader read access")
    repo = head["repo_id"]
    info = api.model_info(repo, revision=args.revision, files_metadata=True)
    if info.sha != args.revision or not info.private or info.gated != "auto":
        raise ValueError("expected the private upload commit with the Apertus auto gate")
    remote = {f.rfilename: f for f in info.siblings}
    if set(remote) - {".gitattributes"} != set(expected) | {"SHA256SUMS"}:
        raise ValueError("Hub file inventory differs from the release manifest")
    for name, digest in expected.items():
        if remote[name].lfs and remote[name].lfs.sha256 != digest:
            raise ValueError(f"Hub LFS digest differs for {name}")
    # HF can reuse its global cache even when local_dir is new. Force a fresh transfer.
    args.destination.mkdir(parents=True, exist_ok=False)
    snapshot_download(repo, revision=info.sha, local_dir=args.destination, force_download=True)
    for name, digest in expected.items():
        if file_sha256(args.destination / name) != digest:
            raise ValueError(f"downloaded bytes differ for {name}")
    sums = "".join(f"{expected[name]}  {name}\n" for name in sorted(expected))
    if (args.destination / "SHA256SUMS").read_text() != sums:
        raise ValueError("downloaded SHA256SUMS differs from the independent release manifest")
    print(json.dumps(dict(repo_id=repo, revision=info.sha, reviewer=reviewer,
                          uploader=args.uploader, verified_files=len(expected),
                          target_revision=head["target_revision"]), indent=2))


if __name__ == "__main__":
    main()
