#!/bin/bash
# Runs one deployment in its own Slurm step. Both deployments use the same four GPUs.
set -euo pipefail
umask 077
ulimit -c 0
run=$(realpath "$1")
arm=$2
depth=3
matched=0
compact=0
pool_bytes=17179869184
long_block=''
case "$arm" in
    plain|dspark-k3|plain-smoke|admission-plain) ;;
    plain-long)
        [[ "${CHONK_PAIR:-mask}" == long && "${CHONK_LONG_BLOCK:-}" == serial ]]
        long_block=serial
        export VLLM_USE_V2_MODEL_RUNNER=1 ;;
    admission-k[3457]) depth=${arm#admission-k} ;;
    snapshot) matched=1 ;;
    recover) matched=1; compact=1 ;;
    depth-k[123]) depth=${arm#depth-k}; matched=1; compact=1 ;;
    compact-k[357]|snapshot-k[57])
        [[ "${CHONK_PAIR:-mask}" == long ]]
        long_block=${CHONK_LONG_BLOCK:?long-study block}
        depth=${arm##*k}
        matched=1
        if [[ "$arm" == compact-k* ]]; then compact=1; fi ;;
    *) exit 2 ;;
esac
out="$run/$arm"
mkdir "$out"
root=/iopsstor/scratch/cscs/$USER/chonk-v02-masked
target="$root/checkpoints/chonk-lc-16k-v0.2-iter_0018315"
drafter="$root/checkpoints/dspark_chonk-sft-v0.2-iter18315_dapo-regen-full_2026-11-24_full_e5end"
export SPEC="$root/overlays/$SLURM_JOB_ID" OV="$run/overlay_vllm0.28.0_apertus2"
mkdir -p "$SPEC"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME="$root/hf-cache" XDG_CACHE_HOME="$root/runtime-cache"
cache="$root/runtime-cache/$CHONK_SOURCE"
export VLLM_CACHE_ROOT="$cache/vllm" FLASHINFER_WORKSPACE_BASE="$cache"
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export TORCH_EXTENSIONS_DIR="$cache/torch-extensions" TORCH_HOME="$cache/torch"
export CUDA_CACHE_PATH="$cache/cuda" PIP_CACHE_DIR="$cache/pip"
mkdir -p "$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH"
unset NCCL_NET
export NCCL_NET_PLUGIN=none VLLM_ENGINE_READY_TIMEOUT_S=1800 VLLM_NO_USAGE_STATS=1
export PYTHONUNBUFFERED=1
python3 -c 'import vllm; assert vllm.__version__.split("+")[0] == "0.28.0", vllm.__version__'
if ((matched)); then
    base=$(python3 -c 'from pathlib import Path; import vllm; print(Path(vllm.__file__).parent)')
    python3 "$run/launch/compact-v028/prepare_overlay.py" "$base" "$OV" "$out/patched-overlay"
    export OV="$out/patched-overlay" SPEC="$out/runtime-overlay" VLLM_USE_V2_MODEL_RUNNER=1
    mkdir -p "$SPEC"
fi
source "$run/launch/apertus2_overlay.sh" > "$out/overlay.log" 2>&1
python3 - <<'PY' > "$out/runtime.txt"
from pathlib import Path
import sys
import torch
import vllm
from vllm.model_executor.models.registry import ModelRegistry
print(sys.version, torch.__version__, torch.version.cuda, vllm.__version__, Path(vllm.__file__))
assert 'Apertus2KDAForCausalLM' in ModelRegistry.get_supported_archs()
PY
python3 -m pip freeze > "$out/packages.txt"
cmd=(vllm serve "$target" --served-model-name chonk --host 127.0.0.1 --port 8000
     --trust-remote-code --dtype bfloat16 --moe-backend triton
     --tensor-parallel-size 1 --data-parallel-size 4 --enable-expert-parallel
     --all2all-backend allgather_reducescatter --api-server-count 1
     --max-model-len 16384 --max-num-seqs 256 --max-num-batched-tokens 16384
     --gpu-memory-utilization 0.88 --no-enable-prefix-caching --kv-cache-dtype fp8
     --seed 42)
vllm serve --help=all > "$out/serve-help.txt" 2>&1
if grep -q -- '--enable-per-request-metrics' "$out/serve-help.txt"; then
    cmd+=(--enable-per-request-metrics)
fi
if [[ "$arm" == dspark-k3 || "$arm" == admission-k* || "$matched" == 1 ]]; then
    adaptive=""
    if [[ "$arm" == depth-k* || -n "$long_block" ]]; then
        adaptive=',"enable_adaptive_verification":false'
    fi
    cmd+=(--speculative-config "{\"method\":\"dspark\",\"model\":\"$drafter\",\"num_speculative_tokens\":$depth$adaptive}")
fi
if ((matched)); then
    cmd+=(--additional-config '{"chonk_kda_matched_core":true}' --mamba-backend triton
          --kv-cache-memory-bytes "$pool_bytes")
    if ((compact)); then cmd+=(--use-replayssm); fi
    python3 "$run/launch/compact-v028/check_layout.py" "$target/config.json" --depth "$depth" > "$out/layout.json"
fi
if [[ "$arm" == admission-* || "$arm" == plain-long ]]; then
    cmd+=(--kv-cache-memory-bytes "$pool_bytes")
fi
if [[ "${CHONK_PAIR:-mask}" == fixed-admitted ]]; then
    cmd+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$out/profiles\",\"ignore_frontend\":true,\"delay_iterations\":12,\"max_iterations\":4,\"torch_profiler_with_stack\":false}")
fi
printf '%q ' "${cmd[@]}" > "$out/serve-command.sh"
printf '\n' >> "$out/serve-command.sh"
env | grep -E '^(NCCL_NET_PLUGIN|VLLM_CACHE_ROOT|VLLM_ENGINE_READY_TIMEOUT_S|VLLM_USE_V2_MODEL_RUNNER|PYTHONPATH|HF_HUB_OFFLINE|FLASHINFER_WORKSPACE_BASE|TRITON_CACHE_DIR|TORCHINDUCTOR_CACHE_DIR|TORCH_EXTENSIONS_DIR|TORCH_HOME|CUDA_CACHE_PATH|PIP_CACHE_DIR)=' > "$out/serve-environment.txt"
if [[ -n "$long_block" && "$arm" != plain-long ]]; then
    python3 "$run/launch/provenance.py" "$run" "$arm" "$target" "$drafter" \
        --depth "$depth" --pool-bytes "$pool_bytes" > "$out/deployment.json"
    if [[ "$long_block" == smoke && "$arm" == snapshot-k* ]]; then
        python3 "$run/launch/compact-v028/check_commit_context.py" "$target" --depth "$depth" \
            > "$out/commit-context.json" 2> "$out/commit-context.log"
        python3 "$run/launch/check_trained_prefixes.py" "$target" "$run/kda-prefixes-k${depth}.json" \
            --depth "$depth" > "$out/kda-prefixes.log" 2>&1
    fi
fi
date -u --iso-8601=seconds > "$out/start-time.txt"
nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,utilization.gpu,power.draw --format=csv,nounits -l 1 > "$out/gpu.csv" &
monitor=$!
"${cmd[@]}" > "$out/serve.log" 2>&1 &
server=$!
cleanup() { kill "$server" "$monitor" 2>/dev/null || true; }
trap cleanup EXIT
for ((i=0;i<360;i++)); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then break; fi
    kill -0 "$server" || { tail -n 18 "$out/serve.log"; exit 1; }
    sleep 5
done
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
curl -fsS http://127.0.0.1:8000/v1/models > "$out/served-models.json"
date -u --iso-8601=seconds > "$out/ready-time.txt"
if [[ "$arm" == plain-long ]]; then
    python3 "$run/launch/compact-v028/greedy_smoke.py" capture \
        --base-url http://127.0.0.1:8000 --model chonk --target "$target" --prompts "$run/prompts.json" \
        --round 6 --serial-rank 0 --arm plain --output "$out/greedy" > "$out/greedy-client.log" 2>&1
    date -u --iso-8601=seconds > "$out/complete-time.txt"
    exit 0
fi
if [[ -n "$long_block" ]]; then
    round=6
    mode=snapshot
    capture_args=()
    if ((compact)); then mode=recover; fi
    if [[ "$long_block" == serial ]]; then
        capture_args+=(--serial-rank 0)
    elif [[ "$long_block" == round-* ]]; then
        round=${long_block#round-}
        round=${round%-r*}
    fi
    grep -F "Chonk matched KDA: $mode, query window=$((depth + 1))," \
        "$out/serve.log" > "$out/backend.log"
    grep -F 'reserved 16.0 GiB memory for KV Cache' "$out/serve.log" > "$out/cache-budget.log"
    python3 "$run/launch/compact-v028/greedy_smoke.py" capture \
        --base-url http://127.0.0.1:8000 --model chonk --target "$target" --prompts "$run/prompts.json" \
        --round "$round" --depth "$depth" --arm "$mode" --output "$out/greedy" \
        "${capture_args[@]}" \
        > "$out/greedy-client.log" 2>&1
    verify=(python3 "$run/launch/verify_depth.py")
    "${verify[@]}" "$out/greedy" --depth "$depth"
    if [[ "$long_block" == serial ]]; then
        date -u --iso-8601=seconds > "$out/complete-time.txt"
        exit 0
    elif [[ "$long_block" == smoke ]]; then
        python3 "$run/launch/fixed_admitted.py" --target "$target" --prompts "$run/prompts.json" \
            --output "$out/fixed" --loads 1 16 --require-full-load --provenance "$out/deployment.json" \
            > "$out/fixed-client.log" 2>&1
        for cell in "$out"/fixed/timing-*; do "${verify[@]}" "$cell" --depth "$depth"; done
        python3 "$run/launch/admission_window.py" --target "$target" --prompts "$run/prompts.json" \
            --output "$out/window" --provenance "$out/deployment.json" --require-full-offer \
            > "$out/admission-client.log" 2>&1
    else
        python3 "$run/launch/scheduler_samples.py" "$out/scheduler.jsonl" &
        sampler=$!
        trap 'kill "$sampler" 2>/dev/null || true; cleanup' EXIT
        args=(python3 "$run/launch/masked_round.py" --base-url http://127.0.0.1:8000 --model chonk
              --prompts "$run/prompts.json" --tokenizer "$target" --round "$round" --mask on
              --output "$out/$long_block" --require-server-timing --metrics-flush-s 12
              --retain-progress --provenance "$out/deployment.json")
        printf '%q ' "${args[@]}" > "$out/$long_block-command.sh"
        printf '\n' >> "$out/$long_block-command.sh"
        "${args[@]}" > "$out/$long_block-client.log" 2>&1
        "${verify[@]}" "$out/$long_block" --depth "$depth"
    fi
    date -u --iso-8601=seconds > "$out/complete-time.txt"
    exit 0
fi
if [[ "$arm" == admission-* ]]; then
    python3 "$run/launch/admission_window.py" --target "$target" --prompts "$run/prompts.json" --output "$out/window"
    date -u --iso-8601=seconds > "$out/complete-time.txt"
    exit 0
fi
if [[ "${CHONK_PAIR:-mask}" == fixed-admitted ]]; then
    python3 "$run/launch/fixed_admitted.py" --target "$target" --prompts "$run/prompts.json" --output "$out/fixed" --profile-dir "$out/profiles" > "$out/fixed-client.log" 2>&1
    date -u --iso-8601=seconds > "$out/complete-time.txt"
    exit 0
fi
cells=(1-on 2-off 3-on)
if [[ "$matched" == 1 || "$arm" == plain-smoke ]]; then
    label=$arm
    [[ "$arm" != plain-smoke ]] || label=plain
    [[ "$arm" != depth-k* ]] || label=recover
    tools="$run/launch/compact-v028"
    python3 "$tools/greedy_smoke.py" capture --base-url http://127.0.0.1:8000 --model chonk \
        --target "$target" --prompts "$run/prompts.json" --round 6 --depth "$depth" --arm "$label" --output "$out/greedy"
    if [[ "$arm" == depth-k* ]]; then python3 "$run/launch/verify_depth.py" "$out/greedy" --depth "$depth"; fi
    if [[ "$arm" == plain-smoke ]]; then
        date -u --iso-8601=seconds > "$out/complete-time.txt"
        exit 0
    fi
    if [[ "$arm" == snapshot ]]; then
        gate=0
        python3 "$tools/greedy_smoke.py" compare --plain "$(cat "$run/plain-reference.txt")" \
            --snapshot "$out/greedy" --recover "$run/recover/greedy" --output "$run/greedy-comparison" || gate=$?
        printf '%s\n' "$gate" > "$run/greedy-exitcode.txt"
        # Keep timing observations diagnostic if the cross-model greedy check fails.
    fi
    cells=(1-on 2-on)
    python3 "$run/launch/scheduler_samples.py" "$out/scheduler.jsonl" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || true; cleanup' EXIT
fi
for cell in "${cells[@]}"; do
    mask=${cell#*-}
    args=(python3 "$run/launch/masked_round.py" --base-url http://127.0.0.1:8000 --model chonk
          --prompts "$run/prompts.json" --tokenizer "$target" --round 6 --mask "$mask" --output "$out/$cell")
    printf '%q ' "${args[@]}" > "$out/$cell-command.sh"
    printf '\n' >> "$out/$cell-command.sh"
    date -u --iso-8601=seconds
    echo "Running $arm $cell"
    "${args[@]}" > "$out/$cell-client.log" 2>&1
    if [[ "$arm" == depth-k* ]]; then python3 "$run/launch/verify_depth.py" "$out/$cell" --depth "$depth"; fi
    echo "Finished $arm $cell"
done
date -u --iso-8601=seconds > "$out/complete-time.txt"
