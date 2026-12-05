#!/usr/bin/env bash
# The caller owns cluster-wide part admission. This launcher serializes local output attempts.
set -euo pipefail
umask 007
: "${REPO_ROOT:?}" "${DATA:?}" "${ENVIRONMENT:?}" "${SLURM_JOB_ID:?}"
part="${1:?three-digit part id}"
out="${2:?protected output directory}"
shift 2
[[ "${part}" =~ ^[0-9]{3}$ ]]
target=/capstor/store/cscs/swissai/infra01/hf_models/models/swiss-ai/Apertus-v1.5-70B
prompts="${DATA}/source/prompts"
relative="parts/part-${part}.jsonl"
client="${REPO_ROOT}/methods/dspark/train/thinking-on/regenerate.py"
certify="${REPO_ROOT}/methods/dspark/beverin/teacher-certify.py"
mode=parts
if [[ "${1:-}" == --limit ]]; then mode=pilot; fi
image="$(sed -n 's/^image = "\(.*\)"$/\1/p' "${ENVIRONMENT}")"
revision="$(cat "${REPO_ROOT}/REVISION")"
reference="${DATA}/pilots/49a461c01ab7172c79401c38b423c763c77554fe"

# Slurm provides the full-node CUDA mask. Avoid applying overlapping ROCm masks.
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 NCCL_P2P_DISABLE=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
cache="$(mktemp -d "/tmp/bev-teacher-${SLURM_JOB_ID}.XXXXXX")"
export HF_HOME="${cache}/hf" VLLM_CACHE_ROOT="${cache}/vllm" TRITON_CACHE_DIR="${cache}/triton"
export TORCHINDUCTOR_CACHE_DIR="${cache}/inductor" XDG_CACHE_HOME="${cache}/xdg"
export TORCH_EXTENSIONS_DIR="${cache}/torch" MIOPEN_USER_DB_PATH="${cache}/miopen"
export MIOPEN_CUSTOM_CACHE_DIR="${cache}/miopen"

mkdir -p "${out}"
exec 9>"${out}/generate.lock"
flock -n 9
test -f "${prompts}/READY"
(cd "${prompts}" && grep -F "  ${relative}" SHA256SUMS | sha256sum -c)
if [[ -f "${out}/READY.json" ]]; then
    if [[ "${mode}" == pilot ]]; then
        PYTHONPATH="$(dirname "${client}")${PYTHONPATH:+:${PYTHONPATH}}" \
            python3 "${certify}" "${prompts}/${relative}" "${out}" \
                --reference-runtime "${reference}/launch-4107741/runtime-sha256.txt" --verify-only
    else
        python3 "${client}" --verify-only --out "${out}" --model "${target}" --part "${prompts}/${relative}"
    fi
    exit 0
fi
launch="${out}/launch-${SLURM_JOB_ID}"
mkdir "${launch}"
cp "${ENVIRONMENT}" "${launch}/environment.toml"
(
    while true; do
        date -u +%FT%TZ
        free -b
        amd-smi metric -m --csv || true
        sleep 30
    done
) > "${launch}/memory.log" 2>&1 &
memory_monitor=$!
server=""
cleanup() {
    kill -TERM "${memory_monitor}" 2>/dev/null || true
    if [[ -n "${server}" ]]; then
        kill -TERM -- "-${server}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
date -u +%s > "${launch}/preflight-start.epoch"
python3 "${REPO_ROOT}/methods/dspark/beverin/teacher-runtime.py" \
    "${target}" "${image}" "${reference}/launch-4107741/runtime-sha256.txt" "${launch}"
image_hash="$(cat "${launch}/image-sha256.txt")"
model_hash="$(cat "${launch}/native-model-sha256.txt")"
if [[ -n "${BEVERIN_IMAGE_SHA256:-}" && "${BEVERIN_IMAGE_SHA256}" != "${image_hash}" ]]; then
    echo 'The resolved image differs from the admitted Beverin image.' >&2
    exit 1
fi
printf '%s\n' "git=${revision}" "branch=$(cat "${REPO_ROOT}/SOURCE_BRANCH")" "job=${SLURM_JOB_ID}" \
    "node=$(hostname)" "image_sha256=${image_hash}" "native_model_sha256=${model_hash}" \
    "part=${part}" "mode=${mode}" > "${launch}/run.txt"

command=(vllm serve "${target}" --tensor-parallel-size 4 --dtype bfloat16
    --trust-remote-code --skip-mm-profiling --chat-template-content-format string
    --max-model-len 262144 --gpu-memory-utilization 0.80 --max-num-seqs 256
    --no-enable-log-requests --disable-custom-all-reduce
    --compilation-config.pass_config.fuse_allreduce_rms false --host 127.0.0.1 --port 8000)
printf '%q ' "${command[@]}" > "${launch}/serve-command.txt"
date -u +%s > "${launch}/serve-start.epoch"
setsid "${command[@]}" > "${launch}/server.log" 2>&1 &
server=$!
for ((i=0; i<300; i++)); do
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" 2>/dev/null; then
        date -u +%s > "${launch}/serve-ready.epoch"
        break
    fi
    kill -0 "${server}" 2>/dev/null || break
    sleep 10
done
test -f "${launch}/serve-ready.epoch"

command=(python3 "${client}" --model "${target}" --part "${prompts}/${relative}"
    --out "${out}" --concurrency 256 --image-sha256 "${image_hash}" --native-model-sha256 "${model_hash}" "$@")
printf '%q ' "${command[@]}" > "${launch}/client-command.txt"
"${command[@]}" > "${launch}/client.log" 2>&1
date -u +%s > "${launch}/client-end.epoch"
if [[ "${mode}" == pilot ]]; then
    PYTHONPATH="$(dirname "${client}")${PYTHONPATH:+:${PYTHONPATH}}" \
        python3 "${REPO_ROOT}/methods/dspark/beverin/teacher-context.py" "${target}" \
        > "${launch}/native-context.json" 2> "${launch}/native-context.log"
    PYTHONPATH="$(dirname "${client}")${PYTHONPATH:+:${PYTHONPATH}}" \
        python3 "${certify}" "${prompts}/${relative}" "${out}" \
            --reference-runtime "${reference}/launch-4107741/runtime-sha256.txt" --job "${SLURM_JOB_ID}"
fi
