#!/usr/bin/env bash
# Execute in the archived Qwen image, one independent (target, workload) per GPU.
set -euo pipefail
root=${1:?dedicated scratch root}
repo=$PWD
out=$root/runs/$SLURM_JOB_ID
mkdir -p "$root/runs"
mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
date -u
hostname
cp SOURCE_REVISION "$out/"
cp "$repo/environment.toml" "$out/"
env | sort | grep -E "^SLURM_(JOB_ID|JOB_NAME|JOB_NODELIST|JOB_ACCOUNT|JOB_PARTITION|JOB_GPUS)=" > "$out/slurm.txt"
nvidia-smi > "$out/gpus.txt"
cd "$root/wheels"
sha256sum -c "$repo/experiments/dscale/wheels.sha256"
cd "$root/models"
sha256sum -c "$repo/experiments/dscale/weights.sha256"
cd "$repo"
cache=/tmp/dscale-$SLURM_JOB_ID
mkdir -p "$cache"
export PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$cache/hf" XDG_CACHE_HOME="$cache" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda" DO_NOT_TRACK=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m pip install --no-index --no-deps --target "$cache/libs" "$root"/wheels/*.whl
export PYTHONPATH="$cache/libs:$repo/methods/eagle:$repo/src:/iopsstor/scratch/cscs/faruk_zahiragic/workload-shape-qwen3-4b/pydeps"
python -m pip freeze > "$out/packages.txt"
sha256sum -c results/qwen3-4b/workload-shape/full-20261127-4052179/logs/image.sha256
for model in 4b 8b; do
    data=/iopsstor/scratch/cscs/faruk_zahiragic/workload-shape-qwen3-$model
    manifest=$repo/results/qwen3-$model/workload-shape
    job=4052179
    weights=$manifest/models/target-SHA256SUMS
    if [[ $model = 8b ]]; then
        job=4052231
        weights=$manifest/inputs/models/target/SHA256SUMS
    fi
    mkdir "$out/$model"
    cp "$manifest/full-20261127-$job/cluster-only-sha256.txt" "$out/$model/input-sha256.txt"
    (cd "$data/runs/full-20261127" && grep -E '  (captures/|inputs/corpus-measured.jsonl)' "$out/$model/input-sha256.txt" | sha256sum -c -)
    (cd "$data/models/Qwen--Qwen3-${model^^}" && sha256sum -c "$weights")
done
pids=()
gpu=0
for model in 4b 8b; do
    data=/iopsstor/scratch/cscs/faruk_zahiragic/workload-shape-qwen3-$model
    heads=("$root"/models/"${model^^}"-*)
    for w in math-gsm8k probe-humaneval; do
        CUDA_VISIBLE_DEVICES=$gpu python experiments/dscale/capture.py "$model" "$data/runs/full-20261127" \
            "${heads[0]}" "$w" "$out/$model/$w" > "$out/$model/$w.log" 2>&1 &
        pids+=("$!")
        gpu=$((gpu + 1))
    done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 ))
for model in 4b 8b; do
    python experiments/dscale/fit.py "$out/$model"
done
(cd "$out" && find 4b 8b -type f -print0 | sort -z | xargs -0 sha256sum > artifacts.sha256)
date -u
