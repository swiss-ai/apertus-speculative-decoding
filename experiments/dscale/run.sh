#!/usr/bin/env bash
# Run one independent (target, workload) per GPU.
set -euo pipefail
root=${1:?dedicated scratch root}
repo=$PWD
out=$root/runs/$SLURM_JOB_ID
umask 027
mkdir -p "$root/runs"
mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
date -u
hostname
cp SOURCE_REVISION "$out/"
env | sort | grep -E "^SLURM_(JOB_ID|JOB_NAME|JOB_NODELIST|JOB_ACCOUNT|JOB_PARTITION|JOB_GPUS)=" > "$out/slurm.txt"
nvidia_manifest=results/qwen3-4b/workload-shape/full-20261127-4052179/logs/image.sha256
cd "$root/models"
sha256sum -c "$repo/experiments/dscale/weights.sha256"
cd "$repo"
cache=/tmp/dscale-$SLURM_JOB_ID
mkdir -p "$cache"
export PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$cache/hf" XDG_CACHE_HOME="$cache" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda" DO_NOT_TRACK=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONPATH="$cache/libs:$repo/methods/eagle:$repo/src"
python_bin=python
if [[ ${DSCALE_ROCM:-0} == 1 ]]; then
    python_bin=python3
    smoke_pids=()
    cp experiments/dscale/beverin.toml "$out/environment.toml"
    image=/capstor/store/cscs/swissai/infra01/container-images/vllm_apertus_1.5_rocm.sqsh
    printf '%s  %s\n' 6dd67fb56d2f27aea7abd6d96b6df1ea95a6f74031829f530866a8131a4e7ab3 "$image" > "$out/image.sha256"
    sha256sum -c "$out/image.sha256"
    export UV_CACHE_DIR="$root/uv-cache-x86" TOKENIZERS_PARALLELISM=false
    "$root/uv-x86" pip install --offline --no-deps --link-mode copy \
        --python "$(command -v "$python_bin")" --target "$cache/libs" \
        transformers==4.57.3 huggingface-hub==0.36.0 tokenizers==0.22.1 accelerate==1.12.0
    "$python_bin" experiments/dscale/rocm-preflight.py > "$out/gpus.txt"
else
    cp "$repo/environment.toml" "$out/"
    nvidia-smi > "$out/gpus.txt"
    (cd "$root/wheels" && sha256sum -c "$repo/experiments/dscale/wheels.sha256")
    "$python_bin" -m pip install --no-index --no-deps --target "$cache/libs" "$root"/wheels/*.whl
    export PYTHONPATH="$PYTHONPATH:/iopsstor/scratch/cscs/faruk_zahiragic/workload-shape-qwen3-4b/pydeps"
    cp "$nvidia_manifest" "$out/image.sha256"
    sha256sum -c "$out/image.sha256"
fi
"$python_bin" -m pip freeze > "$out/packages.txt"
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
if [[ ${DSCALE_ROCM:-0} == 1 ]]; then
    for model in 4b 8b; do
        data=/iopsstor/scratch/cscs/faruk_zahiragic/workload-shape-qwen3-$model
        heads=("$root"/models/"${model^^}"-*)
        gpu=0
        [[ $model != 8b ]] || gpu=2
        "$python_bin" experiments/dscale/capture.py "$model" "$data/runs/full-20261127" \
            "${heads[0]}" probe-humaneval "$out/$model/smoke" --smoke --device "cuda:$gpu" \
            > "$out/$model/smoke.log" 2>&1 &
        smoke_pids+=("$!")
    done
    status=0
    for pid in "${smoke_pids[@]}"; do wait "$pid" || status=1; done
    (( status == 0 ))
    "$python_bin" experiments/dscale/rocm-preflight.py "$out"
fi
pids=()
gpu=0
for model in 4b 8b; do
    data=/iopsstor/scratch/cscs/faruk_zahiragic/workload-shape-qwen3-$model
    heads=("$root"/models/"${model^^}"-*)
    for w in math-gsm8k probe-humaneval; do
        if [[ ${DSCALE_ROCM:-0} == 1 ]]; then
            "$python_bin" experiments/dscale/capture.py "$model" "$data/runs/full-20261127" \
                "${heads[0]}" "$w" "$out/$model/$w" --device "cuda:$gpu" > "$out/$model/$w.log" 2>&1 &
        else
            CUDA_VISIBLE_DEVICES=$gpu "$python_bin" experiments/dscale/capture.py "$model" "$data/runs/full-20261127" \
                "${heads[0]}" "$w" "$out/$model/$w" > "$out/$model/$w.log" 2>&1 &
        fi
        pids+=("$!")
        gpu=$((gpu + 1))
    done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 ))
for model in 4b 8b; do
    "$python_bin" experiments/dscale/fit.py "$out/$model"
    if [[ ${DSCALE_ROCM:-0} == 1 ]]; then
        "$python_bin" experiments/dscale/motivation.py "$out/$model" "$out/$model/motivation.json"
        "$python_bin" experiments/dscale/sensitivity.py "$out/$model" "$out/$model/sensitivity.json"
    fi
done
(cd "$out" && find 4b 8b -type f -print0 | sort -z | xargs -0 sha256sum > artifacts.sha256)
date -u
