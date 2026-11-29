#!/bin/bash
# Submit the paired diagnostic from a committed checkout. EDF is a path on Clariden.
set -euo pipefail
edf=${1:?remote EDF path}
dependency=${2:?stage job ID, optionally followed by more IDs separated by colons}
[[ "$edf" =~ ^/[a-zA-Z0-9_.:/-]+$ && "$dependency" =~ ^[0-9]+(:[0-9]+)*$ ]]
sha=$(git rev-parse HEAD)
branch=$(git branch --show-current)
[[ "$branch" =~ ^[a-zA-Z0-9_./-]+$ ]]
paths=(experiments/chonk-rollout/masked experiments/chonk-rollout/masked_round.py)
git diff --quiet HEAD -- "${paths[@]}"
git archive "$sha" "${paths[@]}" | ssh clariden1 "
set -eu
umask 077
root=/iopsstor/scratch/cscs/\$USER/chonk-v02-masked
dest=\$root/source/$sha
mkdir -p \"\$root/source\"
tmp=\$(mktemp -d \"\$root/source/.stage-XXXXXXXX\")
tar -xf - -C \"\$tmp\"
exec 9>\"\$root/source/.lock\"
flock 9
if ! test -d \"\$dest\"; then mv -T \"\$tmp\" \"\$dest\"; else diff -qr \"\$tmp\" \"\$dest\"; rm -r -- \"\$tmp\"; fi"
ssh clariden1 "
set -eu
umask 077
root=/iopsstor/scratch/cscs/\$USER/chonk-v02-masked
dest=\$root/source/$sha
mkdir -p \"\$root/submissions\"
tag=\$(sha256sum '$edf' | cut -d' ' -f1)
pair=\$root/submissions/$sha-\$tag
exec 9>\"\$pair.lock\"
flock 9
if test -s \"\$pair.id\"; then cat \"\$pair.id\"; exit 0; fi
cp '$edf' \"\$pair.toml\"
export CHONK_EDF=\$pair.toml CHONK_SOURCE='$sha' CHONK_BRANCH='$branch'
cd \"\$dest\"
sbatch --parsable --dependency=afterok:$dependency --kill-on-invalid-dep=yes --export=ALL --output=\"\$root/paired-%j.log\" experiments/chonk-rollout/masked/paired.sbatch > \"\$pair.id\"
cat \"\$pair.id\""
