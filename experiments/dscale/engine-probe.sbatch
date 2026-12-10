#!/usr/bin/env bash
# Run matched DFlash engine comparisons on one GPU per compute step.
set -euo pipefail
umask 027
source=${1:?verified Git archive extraction}
root=${2:?dedicated serving experiment root}
platform=${3:-cuda}
mode=${4:-probe}
case "$mode" in probe|profile|trial) ;; *) exit 2 ;; esac
out=$root/runs/$SLURM_JOB_ID
mkdir -p "$root/runs"
mkdir "$out"
cp "$source/SOURCE_REVISION" "$out/"
cp "$source/SOURCE_ARCHIVE.sha256" "$out/"
cp "$source/EXACT_SUBMISSION" "$out/"
if [[ -f $source/SOURCE_OVERLAY.sha256 ]]; then
    cp "$source/SOURCE_OVERLAY.sha256" "$source/SOURCE_OVERLAY_REVISION" "$out/"
fi
hostname > "$out/node.txt"
env | sort | grep -E '^SLURM_(JOB_ID|JOB_NAME|JOB_NODELIST|JOB_ACCOUNT|JOB_PARTITION|JOB_GPUS)=' > "$out/slurm.txt"
cache=/tmp/dscale-serving-$SLURM_JOB_ID
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export HF_HOME="$cache/hf" XDG_CACHE_HOME="$cache/xdg" VLLM_CACHE_ROOT="$cache/vllm"
export CUDA_CACHE_PATH="$cache/cuda" DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
export FLASHINFER_WORKSPACE_BASE="$cache/flashinfer"
env | sort | grep -E '^(TRITON_CACHE_DIR|TORCHINDUCTOR_CACHE_DIR|HF_HOME|XDG_CACHE_HOME|VLLM_CACHE_ROOT|CUDA_CACHE_PATH|FLASHINFER_WORKSPACE_BASE|DO_NOT_TRACK|VLLM_NO_USAGE_STATS)=' \
    > "$out/cache-environment.txt"

trace_root=/iopsstor/scratch/cscs/faruk_zahiragic/dscale-reproduction-dec04
srun_options=(--ntasks=1 --gpus-per-task=1)
case "$platform" in
    cuda)
        image=/capstor/store/cscs/swissai/infra01/container-images/ci/vllm_nvidia_alps-arm64.sqsh
        sed "s|^workdir = .*|workdir = \"$source\"|" \
            "$source/experiments/workload-shape/env-qwen3.toml" > "$out/environment.toml"
        sha256sum "$image" > "$out/image.sha256"
        ;;
    rocm)
        image=/capstor/store/cscs/swissai/infra01/container-images/vllm_apertus_1.5_rocm.sqsh
        cp "$source/experiments/dscale/beverin.toml" "$out/environment.toml"
        printf '%s  %s\n' 6dd67fb56d2f27aea7abd6d96b6df1ea95a6f74031829f530866a8131a4e7ab3 \
            "$image" > "$out/image.sha256"
        sha256sum -c "$out/image.sha256"
        srun_options+=(--network=disable_rdzv_get)
        ;;
    *) printf 'Unknown platform: %s\n' "$platform" >&2; exit 2 ;;
esac
scratch=/iopsstor/scratch/cscs/faruk_zahiragic
(cd "$trace_root/models" && sha256sum -c "$source/experiments/dscale/weights.sha256") > "$out/draft-checks.txt"
cp "$source/experiments/dscale/weights.sha256" "$out/draft.sha256"
status=0
for model in 4b 8b; do
    target=$scratch/workload-shape-qwen3-$model/models/Qwen--Qwen3-${model^^}
    draft=("$trace_root"/models/"${model^^}"-*)
    weights=$source/results/qwen3-$model/workload-shape/models/target-SHA256SUMS
    if [[ $model == 8b ]]; then
        weights=$source/results/qwen3-$model/workload-shape/inputs/models/target/SHA256SUMS
    fi
    (cd "$target" && sha256sum -c "$weights") > "$out/$model-target-checks.txt"
    cp "$weights" "$out/$model-target.sha256"
    commands=(env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 srun "${srun_options[@]}"
        --environment="$out/environment.toml" bash -c 'cd -- "$1" && shift && exec "$@"' _ "$source")
    contract=$source/targets/qwen3-$model/contract.json
    projections=/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/dscale-reproduction-dec04/runs/797744/$model/math-gsm8k/projections.npz
    if [[ $mode == trial ]]; then
        dev=${5:?frozen development prompt root}
        fit=${6:?frozen development checkpoints root}
        confirm=${7:?frozen confirmation prompt root}
        locks=${8:?development locks and confirmation gates directory}
        profile=${9:?completed development timing profile directory}
        settings=$locks/$model-settings.json
        gate=$locks/$model-gate.json
        if ! python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["advance_to_c8_trial"] is not True)' "$gate"; then
            printf '%s trial ineligible\n' "$model" >> "$out/status.txt"
            continue
        fi
        mkdir "$out/$model"
        cp "$settings" "$gate" "$out/$model/"
        trial=("${commands[@]}" python3 "$source/experiments/dscale/engine_trial.py"
            --target "$target" --head "${draft[0]}" --contract "$contract" --development "$dev/$model"
            --confirmation "$confirm/$model" --fit "$fit/$model/final" --projections "$projections"
            --profile "$profile/$model/costs.jsonl" --settings "$settings" --gate "$gate")
        for deployment in plain 0 1 2 3 4 5; do
            command=("${trial[@]}" --output "$out/$model/$deployment")
            if [[ $deployment == plain ]]; then
                command+=(--plain)
            else
                command+=(--reference "$out/$model/plain" --deployment "$deployment")
            fi
            printf '%q ' "${command[@]}" >> "$out/commands.sh"
            printf '\n' >> "$out/commands.sh"
            if "${command[@]}" > "$out/$model/$deployment.log" 2>&1; then
                printf '%s %s passed\n' "$model" "$deployment" >> "$out/status.txt"
            else
                printf '%s %s failed\n' "$model" "$deployment" >> "$out/status.txt"
                status=1
                break
            fi
        done
        continue
    fi
    probe_failed=0
    for arm in plain spec; do
        command=("${commands[@]}" python3 "$source/experiments/dscale/engine_probe.py"
            "$target" "$out/$model-$arm.json" --trace-tokens --contract "$contract")
        if [[ $arm == spec ]]; then
            command+=(--head "${draft[0]}")
        fi
        printf '%q ' "${command[@]}" >> "$out/commands.sh"
        printf '\n' >> "$out/commands.sh"
        if "${command[@]}" > "$out/$model-$arm.log" 2>&1; then
            printf '%s %s passed\n' "$model" "$arm" >> "$out/status.txt"
        else
            printf '%s %s failed\n' "$model" "$arm" >> "$out/status.txt"
            probe_failed=1
            status=1
        fi
    done
    if [[ $mode == profile && $probe_failed == 0 ]]; then
        dev=${5:?frozen development prompt root}
        fit=${6:?frozen development checkpoints root}
        selection=${7:?candidate selection JSON}
        cp "$selection" "$out/candidates.json"
        candidate=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$selection" "$model")
        command=("${commands[@]}" python3 "$source/experiments/dscale/engine_profile.py"
            "$target" "${draft[0]}" "$dev/$model" "$out/$model"
            --model "$model" --contract "$contract"
            --candidate "$candidate" --fit "$fit/$model/final" --projections "$projections")
        if [[ ${8:-} == archived-smoke ]]; then
            command+=(--archived-smoke)
        else
            command+=(--natural-eos)
        fi
        if [[ ${8:-} == wall-only ]]; then
            command+=(--wall-only)
        fi
        printf '%q ' "${command[@]}" >> "$out/commands.sh"
        printf '\n' >> "$out/commands.sh"
        if "${command[@]}" > "$out/$model-profile.log" 2>&1; then
            printf '%s profile passed\n' "$model" >> "$out/status.txt"
        else
            printf '%s profile failed\n' "$model" >> "$out/status.txt"
            status=1
        fi
    fi
done
if [[ $mode != trial ]]; then
    command=("${commands[@]}" python3 "$source/experiments/dscale/check_engine_probe.py"
        "$out" "$out/compatibility.json")
    printf '%q ' "${command[@]}" >> "$out/commands.sh"
    printf '\n' >> "$out/commands.sh"
    "${command[@]}"
fi
cd "$out"
find . -type f ! -name artifacts.sha256 -print0 | sort -z | xargs -0 sha256sum > artifacts.sha256
exit "$status"
