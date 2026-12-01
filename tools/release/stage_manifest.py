"""Assemble a single release directory from its SHA-256 manifest."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def copy_source(source, dest):
    # Older manifests append a parenthetical provenance note to the locator.
    scheme, locator = source.split(" ", 1)[0].split(":", 1)
    if scheme == "repo":
        path = ROOT / locator
    elif scheme == "clariden":
        path = Path(locator)
    elif scheme == "hf-private":
        from huggingface_hub import hf_hub_download

        repository, reference = locator.split("@", 1)
        revision, filename = reference.split("/", 1)
        path = Path(hf_hub_download(repository, filename, revision=revision))
    else:
        raise ValueError(f"unsupported release source {scheme}")

    shutil.copyfile(path, dest)


def file_sha256(path):
    # Cluster stagers also run on Python 3.10.
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stage(manifest, output):
    if output.exists():
        raise FileExistsError(f"release directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".stage-") as temporary:
        payload = Path(temporary) / "payload"
        sums = {}
        for entry in manifest["files"]:
            name = entry["path"]
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts or name in sums or name == "SHA256SUMS":
                raise ValueError(f"invalid release filename {name}")
            dest = payload / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            copy_source(entry["source"], dest)
            if entry.get("bytes") is not None and dest.stat().st_size != entry["bytes"]:
                raise ValueError(f"size mismatch for {name}")
            actual = file_sha256(dest)
            if entry["sha256"] is not None and actual != entry["sha256"]:
                raise ValueError(f"{name}: {actual} differs from {entry['sha256']}")
            sums[name] = actual
        (payload / "SHA256SUMS").write_text("".join(f"{sums[n]}  {n}\n" for n in sorted(sums)))
        payload.rename(output)
    print(f"Staged {len(sums)} files in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path, help="legacy 8B release manifest")
    mode.add_argument("--dspark", choices=["8b-off", "8b-on", "70b-off"])
    parser.add_argument("output", type=Path, help="new directory for this head")
    args = parser.parse_args()
    if args.dspark:
        base = ROOT / "release/dspark"
        checkpoint = json.loads((base / "checkpoints.json").read_text())[args.dspark]
        manifest = json.loads((base / args.dspark / "MANIFEST.json").read_text())
        digests = {f["path"]: f["sha256"] for f in manifest["files"]}
        if not all(digests.values()) or any(
            digests.get(k) != v for k, v in checkpoint["sha256"].items()
        ):
            parser.error("manifest disagrees with frozen checkpoint or lacks a digest")
    else:
        manifest = json.loads(args.manifest.read_text())
    stage(manifest, args.output)


if __name__ == "__main__":
    main()
