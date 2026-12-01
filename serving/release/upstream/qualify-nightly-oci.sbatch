#!/usr/bin/env bash
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --no-requeue

# Run directly from the verified OCI archive if the xfer job cannot pack a squashfs.
set -euo pipefail
umask 077

transfer="${1:?transfer job work directory with manifest, config and OCI archive}"
recipe="${2:?verified serving/release/upstream directory}"
wrapper="${3:?pinned Apertus model PR source}"
target="${4:?pinned 8B target}"
draft="${5:?frozen 8B off DSpark head}"
output="${6:?new results directory}"
digest=2ddc8e63cf5702e9d991c1e7f672d09eab99e667be19a0647f2b04586049d83a
pkg=usr/local/lib/python3.14/dist-packages
mkdir "${output}"
printf 'job=%s nodes=%s\n' "$SLURM_JOB_ID" "$SLURM_JOB_NODELIST" > "${output}/slurm.txt"
printf '%q ' "$0" "$@" > "${output}/command.txt"
printf '\n' >> "${output}/command.txt"
config_digest="$(jq -er .config.digest "${transfer}/manifest.json")"
printf '%s  %s\n' "${digest}" "${transfer}/manifest.json" \
    "${config_digest#sha256:}" "${transfer}/config.json" \
    | sha256sum -c - > "${output}/oci-verification.txt"
sha256sum "${recipe}"/{check-apertus-dspark.py,prepare-nightly-overlay.sh,vllm-apertus-dspark-loader.patch} \
    "${wrapper}" > "${output}/sources.sha256"
test "$(cat "${target}/.revision")" = a411d838600baf0e3635a3daf66fb7c55fc97bb6
printf '%s  %s\n' \
    7da65275c084673689a3afd1c36f4f131c9aa64f6959caf53ff95c1d733b3498 "${draft}/config.json" \
    002d1167be0cd49f0e3ecb04bb0978552936f04567d0ab7c7f5f2180b03eb56a "${draft}/model.safetensors" \
    | sha256sum -c - > "${output}/head-verification.txt"
sha256sum "${target}"/{.revision,config.json,chat_template.jinja} > "${output}/target.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "${output}/gpu.txt"

store="$(mktemp -d /dev/shm/dspark-nightly-oci.XXXXXXXX)"
pc=(podman --root "${store}/root" --runroot "${store}/run")
# This private store exists only within the allocation.
cleanup() {
    "${pc[@]}" system prune -a -f >/dev/null 2>&1 || true
    rm -rf -- "${store}"
}
trap cleanup EXIT

"${pc[@]}" --version > "${output}/podman-version.txt"
"${pc[@]}" load --input "${transfer}/oci.tar" > "${output}/podman-load.log" 2>&1
"${pc[@]}" image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "${config_digest}" \
    > "${output}/image-id.txt"
grep -Fx "${config_digest} linux/arm64" "${output}/image-id.txt"

base="${store}/source"
mkdir "${base}"
"${pc[@]}" run --rm --entrypoint tar "${config_digest}" -c -C / \
    "${pkg}/vllm/config" "${pkg}/vllm/model_executor/models" \
    "${pkg}/vllm/v1/worker/gpu/spec_decode/dspark" | tar -x -C "${base}"

run() {
    local name="$1" status=0 mount
    local volumes=(-v /capstor:/capstor:ro -v "${recipe}:${recipe}:ro" -v "${output}:${output}")
    bash "${recipe}/prepare-nightly-overlay.sh" "${base}" "${wrapper}" "${output}/${name}.source" "${name}" \
        > "${output}/${name}.mounts" 2> "${output}/${name}.prepare.log"
    while IFS= read -r mount; do
        volumes+=(-v "${mount}")
    done < "${output}/${name}.mounts"

    "${pc[@]}" run --rm --entrypoint bash --device nvidia.com/gpu=0 \
        --security-opt label=disable --ipc=host "${volumes[@]}" \
        -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e CUDA_VISIBLE_DEVICES=0 \
        -e "XDG_CACHE_HOME=${output}/${name}-cache" -e "VLLM_CACHE_ROOT=${output}/${name}-cache/vllm" \
        "${config_digest}" -c '
        set -euo pipefail
        python3 - <<PY
import transformers
import vllm
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
from vllm.model_executor.models.apertus_mm import Apertus1p5ForConditionalGeneration
print(Apertus1p5ForConditionalGeneration.__name__)
PY
        exec python3 "$1" "$2" "$3" --k 3
    ' bash "${recipe}/check-apertus-dspark.py" "${target}" "${draft}" \
        > "${output}/${name}.log" 2>&1 || status=$?
    printf '%s\n' "${status}" > "${output}/${name}.exit"
    return "${status}"
}

run model-pr || true
run loader-patch
