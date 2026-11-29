"""Build a new Yu-compatible Python overlay from the pinned vLLM 0.28 installation."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_copy(src, dst, expected):
    if sha(src) != expected:
        raise ValueError(f"source digest mismatch: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def build(package, swiss, output):
    assets = Path(__file__).resolve().parent
    sources = json.loads((assets / "sources.json").read_text())
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "overlay"
        root.mkdir()
        for path, digest in sources["runtime_inputs"].items():
            src = package / Path(path).relative_to("vllm")
            if digest is None:
                if src.exists():
                    raise ValueError(f"expected new upstream module: {src}")
            else:
                verified_copy(src, root / path, digest)
        for path, digest in sources["chonk_inputs"].items():
            verified_copy(swiss / path, root / path, digest)
        for patch in ("upstream-recoverssm.patch", "chonk-kda.patch", "depth-observability.patch"):
            # Never allow an enclosing Git worktree to redirect the patch paths.
            subprocess.run(
                ["patch", "--batch", "--fuzz=0", "-p1", "-i", assets / patch],
                cwd=root,
                check=True,
                stdout=subprocess.DEVNULL,
            )
        for path, digest in sources["output_sha256"].items():
            if sha(root / path) != digest:
                raise ValueError(f"patched file digest mismatch: {path}")
        for path in sorted(root.rglob("*.py")):
            compile(path.read_bytes(), str(path), "exec")
        (root / "BRANCH_COMMIT.txt").write_text(sources["chonk_commit"] + "\n")
        (root / "SHA256SUMS").write_text(
            "".join(f"{sha(p)}  {p.relative_to(root)}\n" for p in sorted(root.rglob("*.py")))
        )
        root.rename(output)
    print(f"Verified and published {len(list(output.rglob('*.py')))} modules at {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="unmodified installed site-packages/vllm")
    parser.add_argument(
        "swiss", type=Path, help="Yu's directory containing vllm/ and BRANCH_COMMIT"
    )
    parser.add_argument("output", type=Path, help="new overlay path on this filesystem")
    args = parser.parse_args()
    build(args.package, args.swiss, args.output)
