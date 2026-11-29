#!/bin/bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=6 --time=00:45:00 --job-name=chonk-claim-score
set -euo pipefail
umask 077
source_dir=${1:?pinned source directory}
id=${2:?completed rollout ID}
[[ $id == 4065749 || $id == 4065983 ]]
scratch=/iopsstor/scratch/cscs/$USER
root=$scratch/chonk-v02-masked
archive=/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/chonk-v02-claim-score-20261129
mkdir -p "$archive"
chmod 700 "$archive"
out="$archive/job-$SLURM_JOB_ID"
mkdir "$out"
cd "$source_dir"
sha256sum -c SHA256SUMS > "$out/inputs-verified.txt"
printf 'job=%s\nrollout_job=%s\nsource_git=%s\nnode=%s\n' "$SLURM_JOB_ID" "$id" "${source_dir##*/}" "$(hostname)" > "$out/provenance.txt"
cp score_claim.py score.py official_worker.py export_worker.py score_claim.sbatch parser-sources.tgz source-pins.txt SHA256SUMS "$out"
runtime="$scratch/chonk-v02-claim-scores/runtime-494c2be7/runtime.tgz"
echo "6eed27ff7086906626c81aa7cf374c1ff1198808f5ddb9d05b358067033ea4a7  $runtime" | sha256sum -c >> "$out/inputs-verified.txt"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
tar xzf "$runtime" -C "$tmp"
export PYTHONPATH="$tmp/runtime-deps:$out" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_TORCH=0
py="$tmp/cpython-3.13.15-linux-x86_64-gnu/bin/python3.13"
"$py" "$out/score_claim.py" "$root/run-$id" "$root/checkpoints/chonk-lc-16k-v0.2-iter_0018315" "$out/counts.json" --cpus "$SLURM_CPUS_PER_TASK" > "$out/score.log" 2>&1
(cd "$out"; find . -type f ! -name SHA256REPORT -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256REPORT; sha256sum -c --status SHA256REPORT; sha256sum SHA256REPORT)
