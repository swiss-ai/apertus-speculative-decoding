#!/usr/bin/env bash
# Mount a pinned SGLang image with the frozen release checkpoint manifest.
# sbatch tools/release/sglang-smoke.sbatch VARIANT IMAGE [PATCHED_SOURCE]
# Set SGLANG_PLAIN_ONLY=1 to exercise the target before loading a drafter.
#SBATCH --job-name=dspark-sglang-smoke
#SBATCH --account=d_research_serving
#SBATCH --partition=debug
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --output=/iopsstor/scratch/cscs/faruk_zahiragic/dspark-release-sglang/smoke-%j.out
set -euo pipefail
umask 0027

variant="${1:?checkpoint variant is required}"
image="${2:?SGLang squashfs image is required}"
overlay="${3:-}"
repo="${SGLANG_RELEASE_SOURCE:-${SLURM_SUBMIT_DIR}}"
scratch="${SGLANG_RUN_ROOT:-/iopsstor/scratch/cscs/faruk_zahiragic/dspark-release-sglang}"
out="$scratch/runs/$SLURM_JOB_ID"
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"

manifest="$repo/release/dspark/checkpoints.json"
target_id=$(jq -er --arg variant "$variant" '.[$variant].target' "$manifest")
target="/capstor/store/cscs/swissai/infra01/hf_models/models/$target_id"
tp=$(jq -er --arg variant "$variant" '.[$variant].tensor_parallel_size' "$manifest")
test -r "$target/config.json"
jq -e --arg variant "$variant" '.[$variant]' "$manifest" > "$out/checkpoint.json"
sha256sum "$target/config.json" "$target/chat_template.jinja" > "$out/target.sha256"
if [[ -f "$repo/REVISION" ]]; then
    cat "$repo/REVISION" > "$out/revision.txt"
else
    git -C "$repo" rev-parse HEAD > "$out/revision.txt"
fi
if [[ -f "$image.sha256" ]]; then
    cp "$image.sha256" "$out/image.sha256"
else
    sha256sum "$image" > "$out/image.sha256" &
    checksum_pid=$!
fi
scontrol show job "$SLURM_JOB_ID" --oneliner > "$out/slurm.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$out/gpus.csv"

mounts="/capstor,/iopsstor,/usr/lib64/libhwloc.so.15:/usr/lib/libhwloc.so.15"
mounts+=",/usr/lib64/libpciaccess.so.0:/usr/lib/libpciaccess.so.0"
mounts+=",/usr/lib64/libxml2.so.2:/usr/lib/libxml2.so.2,/usr/lib64/libnuma.so.1:/usr/lib/libnuma.so.1"
if [[ -n "$overlay" ]]; then
    in_image="${SGLANG_PACKAGE_ROOT:-/sgl-workspace/sglang/python}"
    for path in sglang/srt/{managers/detokenizer_manager.py,models/apertus.py,models/apertus_mm.py,multimodal/processors/apertus_mm.py,multimodal/processors/base_processor.py}; do
        test -f "$overlay/$path"
        sha256sum "$overlay/$path" >> "$out/overlay.sha256"
        mounts+=",$overlay/$path:$in_image/$path"
    done
fi
args=(--target "$target" --tp "$tp" --output "$out")
if [[ "${SGLANG_PLAIN_ONLY:-0}" != 1 ]]; then
    head=$(jq -er --arg variant "$variant" '.[$variant].checkpoint_dir' "$manifest")
    jq -r '.sha256 | to_entries[] | "\(.value)  \(.key)"' "$out/checkpoint.json" > "$out/head.sha256"
    (cd "$head" && sha256sum --check --strict "$out/head.sha256")
    args+=(--head "$head")
fi
if jq -e '.enable_thinking' "$out/checkpoint.json" >/dev/null; then
    args+=(--thinking)
fi

export XDG_CACHE_HOME="$scratch/cache"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
export SGLANG_RAGGED_VERIFY_MODE=static
if [[ -n "${SGLANG_TRANSFORMERS_PATH:-}" ]]; then
    test -r "$SGLANG_TRANSFORMERS_PATH/transformers/__init__.py"
    export PYTHONPATH="$SGLANG_TRANSFORMERS_PATH"
fi
result=0
srun --container-image="$image" --container-mounts="$mounts" --container-workdir="$repo" \
    --container-env=PYTHONPATH python3 "$repo/tools/release/sglang-smoke.py" "${args[@]}" || result=$?
if [[ -n "${checksum_pid:-}" ]]; then
    wait "$checksum_pid"
fi
exit "$result"
