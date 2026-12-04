#!/usr/bin/env bash
# One native 70B TP4 replica per Clariden node. Run through submit.sh.
set -euo pipefail
umask 007
: "${DATA:?}" "${REPO_ROOT:?}" "${MODE:?}" "${REVISION:?}" "${SLURM_JOB_ID:?}"
image_pythonpath="${PYTHONPATH:-}"
. "${REPO_ROOT}/methods/dspark/train/common.sh"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${image_pythonpath}"
scripts="${REPO_ROOT}/methods/dspark/train/thinking-on"
prompts="${DATA}/source/prompts"
case "${MODE}" in
    pilot) part=000; out="${DATA}/pilots/${REVISION}"; options=(--limit 192);;
    parts) printf -v part '%03d' "${SLURM_ARRAY_TASK_ID:?}"
           out="${DATA}/parts/part-${part}"; options=();;
    *) exit 2;;
esac
mkdir -p "${out}"
exec 9>"${out}/generate.lock"
flock -n 9
[[ -f "${prompts}/READY" ]]
cd "${prompts}"
grep -F "  parts/part-${part}.jsonl" SHA256SUMS | sha256sum -c
if [[ -e "${out}/READY.json" ]]; then
    python3 "${scripts}/regenerate.py" --verify-only --out "${out}" --model "${TARGET_MODEL}" --part "${prompts}/parts/part-${part}.jsonl"
    echo "verified previously finished ${out}"; exit 0
fi
if [[ "${MODE}" == parts ]]; then
    test -f "${DATA}/pilots/${REVISION}/READY.json"
fi
cd "${out}"
launch="${out}/launch-${SLURM_JOB_ID}"
mkdir "${launch}"
cp "${ENVIRONMENT:?}" "${launch}/environment.toml"
printf '%s\n' "git=${REVISION}" "branch=experiment/70b-thinking-data-dec04" "job=${SLURM_JOB_ID}" \
    "node=$(hostname)" "image_sha256=f5fc017ff794fa8d80b73dd9a788028a1872dbfc2e21c0de043fb7738c11a0b5" \
    "part=${part}" "mode=${MODE}" > "${launch}/run.txt"
if [[ "${MODE}" == pilot ]]; then
    python3 - "${TARGET_MODEL}" "${launch}/runtime-sha256.txt" <<'PY'
import concurrent.futures, hashlib, json, sys
from pathlib import Path
target, output = map(Path, sys.argv[1:])
pairs = {Path("/capstor/store/cscs/swissai/infra01/container-images/ci/vllm_apertus_1.5_release-arm64.sqsh"):
         "f5fc017ff794fa8d80b73dd9a788028a1872dbfc2e21c0de043fb7738c11a0b5",
         target / "chat_template.jinja": "d23af2850029e9df88bb017e06e0c14a0462604588f1dbe4f519cdfac3e260e0"}
weights = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"].values()
for name in set(weights):
    meta = (target / ".cache/huggingface/download" / (name + ".metadata")).read_text().splitlines()
    if meta[0] != "aeba489e0809b4d72f8fc69701af66cd545f7ec3":
        raise ValueError(f"unexpected release for {name}")
    pairs[target / name] = meta[1]
def check(item):
    path, expected = item
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {path}")
    return f"{actual}  {path}"
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    output.write_text("\n".join(sorted(pool.map(check, pairs.items()))) + "\n")
PY
fi
command=(vllm serve "${TARGET_MODEL}" --tensor-parallel-size 4 --dtype bfloat16
    --trust-remote-code --skip-mm-profiling --chat-template-content-format string
    --max-model-len 262144 --gpu-memory-utilization 0.90 --max-num-seqs 256
    --no-enable-log-requests --compilation-config.pass_config.fuse_allreduce_rms false --port 8000)
printf '%q ' "${command[@]}" > "${launch}/serve-command.txt"
setsid "${command[@]}" > "${launch}/server.log" 2>&1 &
server=$!
trap 'stop_server "${server}"' EXIT
wait_health 8000 "${server}" 2100
client=(python3 "${scripts}/regenerate.py" --model "${TARGET_MODEL}" --part "${prompts}/parts/part-${part}.jsonl"
        --out "${out}" --concurrency 256 "${options[@]}")
printf '%q ' "${client[@]}" > "${launch}/client-command.txt"
"${client[@]}" > "${launch}/client.log" 2>&1
