#!/usr/bin/env bash
# Run inside the patched Swiss AI vLLM image with local, pinned model snapshots.
set -euo pipefail

variant="${1:?usage: serve-dspark.sh VARIANT TARGET_SNAPSHOT DRAFTER_SNAPSHOT}"
target="${2:?target snapshot directory}"
drafter="${3:?drafter snapshot directory}"
shift 3

case "${variant}" in
    8b-off) tp=1; context=32768; k=3 ;;
    8b-on) tp=1; context=32768; k=7 ;;
    70b-off) tp=4; context=131072; k=3 ;;
    *) echo "expected variant 8b-off, 8b-on or 70b-off" >&2; exit 2 ;;
esac
k="${DSPARK_NUM_SPECULATIVE_TOKENS:-${k}}"
case "${k}" in
    1|2|3|4|5|6|7) ;;
    *) echo "DSPARK_NUM_SPECULATIVE_TOKENS must be 1 through 7" >&2; exit 2 ;;
esac
if [ ! -f "${target}/config.json" ] || [ ! -f "${drafter}/config.json" ] ||
   [ ! -f "${drafter}/model.safetensors" ]; then
    echo "expected local target and DSpark snapshot directories" >&2
    exit 2
fi

spec="$(python3 - "${drafter}" "${k}" <<'PY'
import json
import sys

print(json.dumps({
    "method": "dspark",
    "model": sys.argv[1],
    "num_speculative_tokens": int(sys.argv[2]),
}))
PY
)"

exec vllm serve "${target}" \
    --host 0.0.0.0 \
    --chat-template-content-format string \
    --served-model-name apertus-dspark \
    --dtype bfloat16 \
    --tensor-parallel-size "${tp}" \
    --max-model-len "${context}" \
    --gpu-memory-utilization 0.8 \
    --max-num-batched-tokens 16384 \
    --max-num-seqs 256 \
    --no-enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser apertus \
    --compilation-config.pass_config.fuse_allreduce_rms false \
    --speculative-config "${spec}" \
    "$@"
