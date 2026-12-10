#!/usr/bin/env bash
# Observe executed DFlash verifier shapes on the same GPU as the plain target.
set -euo pipefail
umask 027
source=${1:?verified Git archive extraction}
root=${2:?dedicated serving experiment root}
out=$root/runs/$SLURM_JOB_ID
mkdir -p "$root/runs"
mkdir "$out"
cp "$source/SOURCE_REVISION" "$out/"
cp "$source/SOURCE_ARCHIVE.sha256" "$out/"
cp "$source/EXACT_SUBMISSION" "$out/"
hostname > "$out/node.txt"
env | sort | grep -E '^SLURM_(JOB_ID|JOB_NAME|JOB_NODELIST|JOB_ACCOUNT|JOB_PARTITION|JOB_GPUS)=' > "$out/slurm.txt"

image=/capstor/store/cscs/swissai/infra01/container-images/ci/vllm_nvidia_alps-arm64.sqsh
trace_root=/iopsstor/scratch/cscs/faruk_zahiragic/dscale-reproduction-dec04
sed "s|^workdir = .*|workdir = \"$source\"|" \
    "$source/experiments/workload-shape/env-qwen3.toml" > "$out/environment.toml"
sha256sum "$image" > "$out/image.sha256"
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
    commands=(srun --ntasks=1 --gpus-per-task=1 --environment="$out/environment.toml"
        python3 "$source/experiments/dscale/engine_probe.py" "$target")
    for arm in plain spec; do
        command=(env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "${commands[@]}" "$out/$model-$arm.json")
        if [[ $arm == spec ]]; then
            command+=(--head "${draft[0]}")
        fi
        printf '%q ' "${command[@]}" >> "$out/commands.sh"
        printf '\n' >> "$out/commands.sh"
        if "${command[@]}" > "$out/$model-$arm.log" 2>&1; then
            printf '%s %s passed\n' "$model" "$arm" >> "$out/status.txt"
        else
            printf '%s %s failed\n' "$model" "$arm" >> "$out/status.txt"
            status=1
        fi
    done
done
cd "$out"
find . -maxdepth 1 -type f ! -name artifacts.sha256 -print0 | sort -z | xargs -0 sha256sum > artifacts.sha256
exit "$status"
