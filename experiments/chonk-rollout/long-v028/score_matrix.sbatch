#!/bin/bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=6 --time=00:45:00 --job-name=chonk-long-score
set -euo pipefail
umask 077
source_dir=${1:?source repository root}
out=${2:?new protected output directory}
shift 2

scratch=/iopsstor/scratch/cscs/$USER
project=/capstor/store/cscs/swissai/infra01/speculative-decoding
recipe_archive="$project/results-archive/chonk-v02-claim-score-20261129/job-4066061"
reference="$source_dir/results/chonk/v02-claim-score-20261129"
runtime="$scratch/chonk-v02-claim-scores/runtime-494c2be7/runtime.tgz"
target="$scratch/chonk-v02-masked/checkpoints/chonk-lc-16k-v0.2-iter_0018315"
runtime_hash=6eed27ff7086906626c81aa7cf374c1ff1198808f5ddb9d05b358067033ea4a7
mkdir "$out"
cp "$source_dir/experiments/chonk-rollout/long-v028/"{grade_matrix.py,matrix_inputs.py,score_matrix.sbatch} "$out"
cp "$reference/recipe.json" "$out/recipe.json"
cp "$reference/4066061.sha256" "$out/prior-recipe-artifacts.sha256"
for name in score_claim.py score.py official_worker.py export_worker.py parser-sources.tgz source-pins.txt; do
    cp "$recipe_archive/$name" "$out/"
done
(
    cd "$out"
    awk '$2 ~ /^\.\/(score_claim\.py|score\.py|official_worker\.py|export_worker\.py|parser-sources\.tgz|source-pins\.txt)$/' \
        prior-recipe-artifacts.sha256 > scorer.sha256
    [[ $(wc -l < scorer.sha256) == 6 ]]
    sha256sum -c scorer.sha256
    printf '%s  %s\n' "$runtime_hash" "$runtime" | sha256sum -c
) > "$out/inputs-verified.txt"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
printf '%q ' "$0" "$source_dir" "$out" "$@" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
tar xzf "$runtime" -C "$tmp"
export PYTHONPATH="$tmp/runtime-deps:$out" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_TORCH=0
py="$tmp/cpython-3.13.15-linux-x86_64-gnu/bin/python3.13"
"$py" "$out/grade_matrix.py" "$target" "$out/counts.json" --cpus "$SLURM_CPUS_PER_TASK" "$@" > "$out/score.log" 2>&1
(
    cd "$out"
    find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$tmp/SHA256REPORT"
    mv "$tmp/SHA256REPORT" SHA256REPORT
    sha256sum -c --status SHA256REPORT
    sha256sum SHA256REPORT
)
