#!/bin/bash
# One diagnostic deployment inside the verified serial allocation's image.
set -euo pipefail
umask 077
ulimit -c 0
run=$1
serial=$2
arm=$3
tool=$(dirname "$(realpath "$0")")
root=/iopsstor/scratch/cscs/$USER/chonk-v02-masked
target=$root/checkpoints/chonk-lc-16k-v0.2-iter_0018315
drafter=$root/checkpoints/dspark_chonk-sft-v0.2-iter18315_dapo-regen-full_2026-11-24_full_e5end
cmp "$run/target.sha256" "$target/staged.sha256"
cmp "$run/drafter.sha256" "$drafter/staged.sha256"
out="$run/$arm"
export OV="$serial/$arm/patched-overlay"
if [[ "$arm" == plain ]]; then
    export OV="$serial/overlay_vllm0.28.0_apertus2"
    python3 "$tool/check_prefix_scores.py" prepare-plain "$run"
else
    python3 "$tool/check_prefix_scores.py" prepare "$out" "$arm" "$target/tokenizer.json"
    (cd "$OV" && sha256sum -c SHA256SUMS) > "$out/matched-overlay-check.txt"
fi
(cd "$OV" && find vllm -type f -print0 | sort -z | xargs -0 sha256sum) > "$out/model-overlay.sha256"
export SPEC="$out/runtime-overlay" VLLM_USE_V2_MODEL_RUNNER=1
mkdir "$SPEC"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME="$root/hf-cache"
export XDG_CACHE_HOME="$root/runtime-cache/forced-prefix-$SLURM_JOB_ID"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm" FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch-extensions"
mkdir -p "$XDG_CACHE_HOME/.cache/flashinfer" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"
unset NCCL_NET
export NCCL_NET_PLUGIN=none VLLM_ENGINE_READY_TIMEOUT_S=1800 VLLM_NO_USAGE_STATS=1 PYTHONUNBUFFERED=1
source "$run/launch/apertus2_overlay.sh" > "$out/overlay.log" 2>&1
export PYTHONPATH="$tool${PYTHONPATH:+:$PYTHONPATH}"
export CHONK_PREFIX_CASES="$out"
env | LC_ALL=C sort | grep -E \
    '^(CHONK_PREFIX_CASES|PYTHONPATH|HF_HOME|XDG_CACHE_HOME|VLLM_CACHE_ROOT|FLASHINFER_WORKSPACE_BASE|TRITON_CACHE_DIR|TORCHINDUCTOR_CACHE_DIR|CUDA_CACHE_PATH|TORCH_EXTENSIONS_DIR|VLLM_USE_V2_MODEL_RUNNER)=' \
    > "$out/serve-environment.txt"

if [[ "$arm" == compact-k3 ]]; then
    operator="$run/launch/experiments/kda-recovery/check_trained_prefixes.py"
    python3 "$operator" "$target" "$out/kda-prefixes-full.json" --depth 3 > "$out/kda-prefixes-full.log" 2>&1
    python3 "$operator" "$target" "$out/kda-prefixes-ragged.json" --depth 3 --ragged \
        > "$out/kda-prefixes-ragged.log" 2>&1
fi

cmd=(vllm serve "$target" --served-model-name chonk --host 127.0.0.1 --port 8000
     --trust-remote-code --dtype bfloat16 --moe-backend triton
     --tensor-parallel-size 1 --data-parallel-size 4 --enable-expert-parallel
     --all2all-backend allgather_reducescatter --api-server-count 1
     --max-model-len 16384 --max-num-seqs 256 --max-num-batched-tokens 16384
     --gpu-memory-utilization 0.88 --kv-cache-memory-bytes 17179869184
     --no-enable-prefix-caching --kv-cache-dtype fp8 --seed 42 --generation-config vllm
     --no-async-scheduling --worker-cls chonk_prefix_runtime.PrefixWorker
     --scheduler-cls chonk_prefix_runtime.PrefixScheduler)
if [[ "$arm" != plain ]]; then
    depth=${arm##*k}
    cmd+=(--speculative-config "{\"method\":\"dspark\",\"model\":\"$drafter\",\"num_speculative_tokens\":$depth,\"enable_adaptive_verification\":false}"
          --additional-config '{"chonk_kda_matched_core":true}' --mamba-backend triton)
    if [[ "$arm" == compact-* ]]; then cmd+=(--use-replayssm); fi
fi
printf '%q ' "${cmd[@]}" > "$out/serve-command.sh"
printf '\n' >> "$out/serve-command.sh"
python3 -m pip freeze > "$out/packages.txt"

"${cmd[@]}" > "$out/serve.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
url=http://127.0.0.1:8000
for ((i=0; i<360; i++)); do
    if curl -fsS --max-time 3 "$url/health" >/dev/null 2>&1; then break; fi
    kill -0 "$server" || { tail -n 20 "$out/serve.log"; exit 1; }
    sleep 5
done
curl -fsS --max-time 5 "$url/health" >/dev/null
if [[ "$arm" == plain ]]; then
    python3 "$tool/check_prefix_scores.py" replay "$out" "$url"
    python3 "$tool/check_prefix_scores.py" compare "$run"
else
    mode=snapshot
    if [[ "$arm" == compact-* ]]; then mode=recover; fi
    grep -F "Chonk matched KDA: $mode, query window=$((depth + 1))," \
        "$out/serve.log" > "$out/backend.log"
    python3 "$tool/check_prefix_scores.py" capture "$out" "$url"
fi
