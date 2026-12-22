#!/usr/bin/env bash
# Runs inside the training container after the local extraction server is healthy.
set -euo pipefail
umask 077
scripts="$REPO_ROOT/methods/dspark/train/thinking-on"
job="${SLURM_JOB_ID:?}"
node="${SLURM_NODEID:?}"
log="$DSPARK_DIR/runs/$RUN_ID/logs/vllm-provenance-$job-node$node"
echo "4fe50419689e830e724cbb1b2cde25d266f9be4aaaabe1cd251efea05cf61dc4  $log/checkpoint_sha256.txt" | sha256sum -c -
grep -Fq -- '--max-model-len 8193' "$log/vllm_command.txt"
[[ "$node" == 0 ]] || exit 0
export PYTHONDONTWRITEBYTECODE=1 HF_HOME=/tmp/ten-smoke-hf HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/ten-smoke-numba
out="$BEVERIN_DEPLOYMENT"
row="$(mktemp /tmp/ten-pack-XXXXXXXX)"
trap 'rm -f -- "$row"' EXIT
python3 "$scripts/ten_preflight.py" source
CUDA_VISIBLE_DEVICES="" python3 "$scripts/smoke_epochs.py" "$out/synthetic" >"$out/synthetic.log" 2>&1
python3 "$scripts/ten_preflight.py" boundary --row "$row"
python3 "$REPO_ROOT/methods/dspark/train/check_hidden_states.py" \
    --endpoint http://localhost:8001/v1 --target "$TARGET_MODEL" --device cuda:2 \
    --rows "$row" --layers 5 --n 1 2>&1 | tee "$out/boundary-check.log"
python3 "$scripts/ten_preflight.py" admit
