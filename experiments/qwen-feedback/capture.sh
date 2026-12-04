#!/usr/bin/env bash
# Run inside the Qwen shape image, from a verified git archive, on one Clariden node.
set -euo pipefail
repo=$PWD
out=${1:?new result directory}
mkdir "$out"
set -a
source experiments/workload-shape/qwen3-4b.env
set +a
root=$Q/runs/full-20261127
source_results=$repo/results/qwen3-4b/workload-shape
export PYTHONPATH="$repo/methods/tree:$repo/methods/eagle:$repo/src:$TREE_PYDEPS"
exec > >(tee "$out/run.log") 2>&1
date -u
hostname
cat SOURCE_REVISION
env | sort | grep -E '^SLURM_(JOB_ID|JOB_NODELIST|JOB_ACCOUNT|JOB_PARTITION)='
cp SOURCE_REVISION "$out/"
cp "$source_results/full-20261127-4052179/cluster-only-sha256.txt" "$out/input-sha256.txt"
(cd "$root" && sha256sum -c "$out/input-sha256.txt")
(cd "$TARGET" && sha256sum -c "$source_results/models/target-SHA256SUMS")
(cd "$DSPARK" && grep -E '  ./((model.safetensors)|(config.json))$' \
    "$source_results/models/drafter-SHA256SUMS" | sha256sum -c -)
sha256sum -c "$source_results/full-20261127-4052179/logs/image.sha256"
python -m pip freeze > "$out/packages.txt"
pids=()
for shard in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$shard python experiments/qwen-feedback/capture.py \
        "$root" "$DSPARK" "$shard" "$out/shard-$shard.npz" > "$out/shard-$shard.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 ))
(cd "$out" && sha256sum shard-*.npz > derived-sha256.txt)
OPENBLAS_NUM_THREADS=1 python experiments/qwen-feedback/replay.py "$out" "$out/comparison.json"
