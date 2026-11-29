#!/bin/bash
#SBATCH --account=infra01 --partition=xfer --ntasks=1 --cpus-per-task=1 --time=00:05:00 --job-name=chonk-first-token
set -euo pipefail
umask 077
src=${1:?committed reducer and inputs}
root=/iopsstor/scratch/cscs/$USER/chonk-v02-masked
archive=/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/chonk-v02-first-sampled-20261129
mkdir -p "$archive"
out="$archive/job-$SLURM_JOB_ID"
[[ ! -e $out ]]
stage=$(mktemp -d "$archive/.job-$SLURM_JOB_ID.XXXXXXXX")
(cd "$src" && sha256sum -c --status SHA256SUMS)
cp "$src"/{analyze.sbatch,first_token.py,input.sha256} "$stage/"
cd "$stage"
py=/usr/bin/python3.11
"$py" "$src/first_token.py" "$root" "$src" "$stage/comparison.json" --common-prefix
printf 'source=%s\njob=%s\nnode=%s\npython=%s\n' "${src##*/}" "$SLURM_JOB_ID" "$(hostname)" "$("$py" -V)" > provenance.txt
sha256sum analyze.sbatch first_token.py input.sha256 provenance.txt comparison.json > SHA256SUMS
sha256sum -c --status SHA256SUMS
chmod a-w -- *
mv -nT "$stage" "$out"
(cd "$out" && sha256sum -c --status SHA256SUMS && sha256sum SHA256SUMS)
