"""Stage both pinned tokenizer wheels and submit an immutable Clariden CPU scoring job."""

import argparse
import hashlib
import json
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

HASHES = {
    "369cc9fc8cc10cb24143873a0d95438bb8ee257bb80c71989e3ee290e8d72c67",
    "2249487018adec45d6e3554c71d46eb39fa8ea67156c640f7513eb26f318cec7",
}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("jobs", type=int, nargs="+")
    cli.add_argument("--after", type=int, help="wait for this serving job to finish")
    args = cli.parse_args()
    dependency = f"--dependency=afterany:{args.after}" if args.after else ""
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    base = Path("experiments/chonk-rollout/answer-check")
    with urllib.request.urlopen("https://pypi.org/pypi/tokenizers/0.22.2/json", timeout=30) as resp:
        wheels = json.load(resp)["urls"]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        for name in ("score.py", "score_cells.sbatch"):
            (p / name).write_bytes(subprocess.check_output(["git", "show", f"{sha}:{base / name}"]))
        for w in wheels:
            if w["digests"]["sha256"] not in HASHES:
                continue
            with urllib.request.urlopen(w["url"], timeout=60) as resp:
                data = resp.read()
            if hashlib.sha256(data).hexdigest() != w["digests"]["sha256"]:
                raise ValueError("Tokenizer wheel failed SHA-256")
            (p / w["filename"]).write_bytes(data)
        if len(list(p.glob("*.whl"))) != 2:
            raise ValueError("Missing pinned platform wheel")
        (p / "SHA256SUMS").write_text(
            "".join(
                f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n"
                for f in sorted(p.iterdir())
            )
        )
        files = list(p.iterdir())
        with tarfile.open(p / "package.tar", "w") as archive:
            for f in files:
                archive.add(f, arcname=f.name)
        jobs = " ".join(map(str, args.jobs))
        cmd = f"""set -eu
umask 077
root=/iopsstor/scratch/cscs/$USER/chonk-v02-masked
src=$root/score-source/{sha}
mkdir -p "$root/score-source"
tmp=$(mktemp -d "$root/score-source/.incoming-XXXXXX")
tar -xf - -C "$tmp"
(cd "$tmp" && sha256sum -c SHA256SUMS >/dev/null)
(
  flock -x 9
  if test -d "$src"; then diff -qr "$tmp" "$src"; rm -r "$tmp"; else mv -T "$tmp" "$src"; fi
) 9>"$root/score-source/.stage.lock"
export SCORE_DIR="$src" SCORE_SHA="{sha}"
out="$root/boxed-answer-%j.log"
sbatch --parsable {dependency} --output="$out" "$src/score_cells.sbatch" {jobs}"""
        with (p / "package.tar").open("rb") as package:
            subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ControlPath=none", "clariden1", cmd],
                stdin=package,
                check=True,
            )


if __name__ == "__main__":
    main()
