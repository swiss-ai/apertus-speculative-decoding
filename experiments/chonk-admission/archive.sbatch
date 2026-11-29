#!/bin/bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=2 --time=00:30:00 --job-name=chonk-admission-archive
set -euo pipefail
umask 077
id=${1:?completed admission job}
src=${2:?immutable reducer directory}
[[ $id =~ ^[0-9]+$ ]]
root=/iopsstor/scratch/cscs/$USER/chonk-v02-masked
archive=/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/chonk-v02-admission-20261129
dest="$archive/job-$id"
mkdir -p "$archive"
if test -d "$dest"; then (cd "$dest" && sha256sum -c --quiet SHA256SUMS); exit; fi
staging=$(mktemp -d "$archive/.job-$id-XXXXXX")
cp "$src"/{archive.sbatch,measure.py} "$staging/"
printf 'reducer_commit=%s\narchive_job=%s\n' "${src##*/}" "$SLURM_JOB_ID" > "$staging/archive.txt"
sacct -X -nP -j "$id" -o JobID,State,ElapsedRaw,AllocTRES%110,NodeList,Start,End > "$staging/accounting.psv"
state=$(awk -F'|' -v id="$id" '$1==id {print $2}' "$staging/accounting.psv")
case "$state" in COMPLETED|FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED) ;; *) exit 2 ;; esac
cd "$root"
find "run-$id" "paired-$id.log" -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum > "$staging/raw-files.sha256"
tar cf - -- "run-$id" "paired-$id.log" | gzip -1 > "$staging/raw.tar.gz"
gzip -t "$staging/raw.tar.gz"
if [[ $state == COMPLETED ]]; then
    /usr/bin/python3.11 "$staging/measure.py" reduce "run-$id" "$staging/summary.json"
fi
(cd "$staging" && find . -maxdepth 1 -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum) > "$staging.manifest"
mv "$staging.manifest" "$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
mv -nT "$staging" "$dest"
(cd "$dest" && sha256sum -c --quiet SHA256SUMS && sha256sum SHA256SUMS)
