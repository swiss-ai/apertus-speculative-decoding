#!/bin/bash
# Runs one deployment in its own Slurm step. Both deployments use the same four GPUs.
set -euo pipefail
umask 077
ulimit -c 0
run=$(realpath "$1")
arm=$2
case "$arm" in plain|dspark-k3) ;; *) exit 2 ;; esac
out="$run/$arm"
mkdir "$out"
root=/iopsstor/scratch/cscs/$USER/chonk-v02-masked
target="$root/checkpoints/chonk-lc-16k-v0.2-iter_0018315"
drafter="$root/checkpoints/dspark_chonk-sft-v0.2-iter18315_dapo-regen-full_2026-11-24_full_e5end"
export SPEC="$root/overlays/$SLURM_JOB_ID" OV="$run/overlay_vllm0.28.0_apertus2"
mkdir -p "$SPEC"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME="$root/hf-cache" XDG_CACHE_HOME="$root/runtime-cache"
export VLLM_CACHE_ROOT="$root/runtime-cache/vllm"
unset NCCL_NET
export NCCL_NET_PLUGIN=none VLLM_ENGINE_READY_TIMEOUT_S=1800
export PYTHONUNBUFFERED=1
python3 -c 'import vllm; assert vllm.__version__.split("+")[0] == "0.28.0", vllm.__version__'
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
if [[ "$arm" == dspark-k3 ]]; then
    cmd+=(--speculative-config "{\"method\":\"dspark\",\"model\":\"$drafter\",\"num_speculative_tokens\":3}")
fi
printf '%q ' "${cmd[@]}" > "$out/serve-command.sh"
printf '\n' >> "$out/serve-command.sh"
env | grep -E '^(NCCL_NET_PLUGIN|VLLM_CACHE_ROOT|VLLM_ENGINE_READY_TIMEOUT_S|PYTHONPATH|HF_HUB_OFFLINE)=' > "$out/serve-environment.txt"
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
for cell in 1-on 2-off 3-on; do
    mask=${cell#*-}
    args=(python3 "$run/launch/masked_round.py" --base-url http://127.0.0.1:8000 --model chonk
          --prompts "$run/prompts.json" --tokenizer "$target" --round 6 --mask "$mask" --output "$out/$cell")
    printf '%q ' "${args[@]}" > "$out/$cell-command.sh"
    printf '\n' >> "$out/$cell-command.sh"
    date -u --iso-8601=seconds
    echo "Running $arm $cell"
    "${args[@]}" > "$out/$cell-client.log" 2>&1
    echo "Finished $arm $cell"
done
date -u --iso-8601=seconds > "$out/complete-time.txt"
