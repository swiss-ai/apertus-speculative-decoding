#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob
umask 027
root=$1
prior=${2:-}
out=$root/runs/$SLURM_JOB_ID
repo=$PWD
old_scratch=/iopsstor/scratch/cscs/faruk_zahiragic/dscale-reproduction-dec04
archive=/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/dscale-reproduction-dec04
archive_run=$archive/runs/797744
frozen=$root/split
exec > >(tee "$out/run.log") 2>&1
date -u
hostname
cp SOURCE_REVISION "$out/"
cp experiments/dscale/beverin.toml "$out/environment.toml"
module_path="$repo/methods/eagle:$repo/src:$repo/experiments/dscale"
export PYTHONPATH="$module_path"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export UV_CACHE_DIR="$old_scratch/uv-cache-x86"
cache=/tmp/dscale-length-$SLURM_JOB_ID
mkdir "$cache"
export HF_HOME="$cache/hf" XDG_CACHE_HOME="$cache" VLLM_WORKER_MULTIPROC_METHOD=spawn
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export VLLM_CACHE_ROOT="$cache/vllm"
python_bin=$(command -v python3)
image=/capstor/store/cscs/swissai/infra01/container-images/vllm_apertus_1.5_rocm.sqsh
printf '%s  %s\n' 6dd67fb56d2f27aea7abd6d96b6df1ea95a6f74031829f530866a8131a4e7ab3 "$image" > "$out/image.sha256"
sha256sum -c "$out/image.sha256"
printf '%s  %s\n' \
    ec831939765474162efb6c8c813e2b10908b26b04eaf98ac3e2972fa12d189b9 "$old_scratch/uv-x86" \
    | sha256sum -c -
"$old_scratch/uv-x86" pip install --offline --no-deps --link-mode copy \
    --python "$python_bin" --target "$cache/libs" \
    transformers==4.57.3 huggingface-hub==0.36.0 tokenizers==0.22.1 accelerate==1.12.0
"$python_bin" -m pip freeze > "$out/generation-packages.txt"
"$python_bin" -m pip freeze --path "$cache/libs" > "$out/capture-overlay-packages.txt"
"$python_bin" -c 'import vllm; print(vllm.__version__)' > "$out/vllm-version.txt"
PYTHONPATH="$cache/libs:$module_path" "$python_bin" -c \
    'from runpy import run_path; run_path("experiments/dscale/rocm-preflight.py")["check_devices"]("gfx942")' \
    > "$out/gpus.txt"
(cd "$frozen" && sha256sum -c inputs.sha256)
cp "$frozen/inputs.sha256" "$out/frozen-inputs.sha256"
cp "$frozen/manifest.json" "$out/frozen-split.json"
cp experiments/dscale/weights.sha256 "$out/heads.sha256"
(cd "$archive/models" && sha256sum -c "$out/heads.sha256")
printf '%s  %s\n' \
    624e6e76b905778c2c032d13461fdd8b9a91b60fcc2b4d3fe5d0e446e3a14d96 "$archive_run/archive-files.sha256" \
    | sha256sum -c -
awk '/\/math-gsm8k\/projections\.npz$/ { print }' "$archive_run/archive-files.sha256" \
    > "$out/projections.sha256"
test "$(wc -l < "$out/projections.sha256")" -eq 2
(cd "$archive_run" && sha256sum -c "$out/projections.sha256")
for model in 4b 8b; do
    data=/iopsstor/scratch/cscs/faruk_zahiragic/workload-shape-qwen3-$model
    weights=results/qwen3-$model/workload-shape/models/target-SHA256SUMS
    if [[ $model == 8b ]]; then
        weights=results/qwen3-$model/workload-shape/inputs/models/target/SHA256SUMS
    fi
    cp "$weights" "$out/$model-target.sha256"
    (cd "$data/models/Qwen--Qwen3-${model^^}" && sha256sum -c "$out/$model-target.sha256")
done

if [[ -n $prior ]]; then
    test "$prior" != "$out"
    for file in frozen-inputs.sha256 frozen-split.json heads.sha256 projections.sha256 \
        4b-target.sha256 8b-target.sha256 image.sha256 gpus.txt \
        generation-packages.txt capture-overlay-packages.txt; do
        cmp "$prior/$file" "$out/$file"
    done
    test "$(tail -n 1 "$prior/vllm-version.txt")" = "$(tail -n 1 "$out/vllm-version.txt")"
    (cd "$prior" && find development -type f \
        \( -name 'trace-*.npz' -o -name '*-reference.json' \) -print0 \
        | sort -z | xargs -0 sha256sum > "$out/reused-results.partial")
    mv "$out/reused-results.partial" "$out/reused-results.sha256"
    (cd "$prior" && sha256sum --strict --quiet -c "$out/reused-results.sha256")
    printf '%s\n' "$prior" > "$out/reuses-run.txt"
fi

run_cell() (
    set -euo pipefail
    split=$1
    model=$2
    workload=$3
    gpu=$4
    export CUDA_VISIBLE_DEVICES="$gpu" HIP_VISIBLE_DEVICES="$gpu"
    export TRITON_CACHE_DIR="$cache/triton-$gpu" TORCHINDUCTOR_CACHE_DIR="$cache/inductor-$gpu"
    export VLLM_CACHE_ROOT="$cache/vllm-$gpu"
    "$python_bin" -c 'import torch; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_properties(0))'
    ctx=40960
    [[ $model != 8b ]] || ctx=32768
    prompt="$frozen/$split/$model/$workload.jsonl"
    target="targets/qwen3-$model/contract.json"
    trajectory="$out/$split/$model/$workload-reference.json"
    heads=("$archive"/models/"${model^^}"-*)
    test "${#heads[@]}" -eq 1
    generate=(
        "$python_bin" -m apertus_eagle.verify_offline capture --mode plain --contract "$target"
        --prompts "$prompt" --limit 0 --max-tokens 512 --cap-sweep 0 --max-model-len "$ctx"
        --gpu-memory-utilization 0.85 --output "$trajectory"
    )
    capture=(
        "$python_bin" experiments/dscale/length/capture_fresh.py "$model" "$workload" "$split"
        "$frozen/manifest.json" "$prompt" "$trajectory" "${heads[0]}"
        "$archive_run/$model/math-gsm8k/projections.npz" "$out/$split/$model/$workload"
    )
    previous="$prior/$split/$model/$workload-reference.json"
    if [[ -n $prior && -s $previous ]]; then
        cp "$previous" "$trajectory"
        cmp "$previous" "$trajectory"
        printf '%s\n' "$previous" > "$out/$split/$model/$workload-reference-source.txt"
        capture+=(--reuse "$prior/$split/$model/$workload")
    else
        printf '%q ' "${generate[@]}" > "$out/$split/$model/$workload-generation.command"
        printf '\n' >> "$out/$split/$model/$workload-generation.command"
        "${generate[@]}"
    fi
    printf '%q ' "${capture[@]}" > "$out/$split/$model/$workload-capture.command"
    printf '\n' >> "$out/$split/$model/$workload-capture.command"
    PYTHONPATH="$cache/libs:$module_path" "${capture[@]}"
)

for split in development confirmation; do
    mkdir -p "$out/$split/4b" "$out/$split/8b"
    gpu=0
    pids=()
    for model in 4b 8b; do
        for workload in math-gsm8k probe-humaneval; do
            run_cell "$split" "$model" "$workload" "$gpu" \
                > "$out/$split/$model/$workload.log" 2>&1 &
            pids+=("$!")
            gpu=$((gpu + 1))
        done
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    (( status == 0 ))
    (cd "$out/$split" && find 4b 8b -type f -print0 | sort -z | xargs -0 sha256sum > artifacts.sha256)
    date -u > "$out/$split/COMPLETE"
done
date -u
