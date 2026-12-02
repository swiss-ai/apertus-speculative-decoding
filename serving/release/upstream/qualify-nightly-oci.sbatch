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
image="${config_digest#sha256:}"
printf '%s  %s\n' "${digest}" "${transfer}/manifest.json" \
    "${image}" "${transfer}/config.json" \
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
pc=(podman --cgroup-manager=cgroupfs --root "${store}/root" --runroot "${store}/run")
# This private store exists only within the allocation.
cleanup() {
    "${pc[@]}" system prune -a -f >/dev/null 2>&1 || true
    rm -rf -- "${store}"
}
trap cleanup EXIT

"${pc[@]}" --version > "${output}/podman-version.txt"
echo "Loading the verified ARM64 vLLM image"
"${pc[@]}" load --input "${transfer}/oci.tar" > "${output}/podman-load.log" 2>&1
"${pc[@]}" image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "${image}" \
    > "${output}/image-id.txt"
read -r installed_id installed_platform < "${output}/image-id.txt"
if [[ "${installed_id#sha256:}" != "${image}" || "${installed_platform}" != linux/arm64 ]]; then
    printf 'Unexpected image: %s %s\n' "${installed_id}" "${installed_platform}" >&2
    exit 1
fi

base="${store}/source"
mkdir "${base}"
"${pc[@]}" run --pull=never --network=none --cgroups=disabled --rm --entrypoint tar "${image}" -c -C / \
    "${pkg}/vllm/config" "${pkg}/vllm/model_executor/models" \
    "${pkg}/vllm/v1/worker/gpu/spec_decode/dspark" 2> "${output}/podman-extract.log" | tar -x -C "${base}"

prepare() {
    local name="$1"
    bash "${recipe}/prepare-nightly-overlay.sh" "${base}" "${wrapper}" "${output}/${name}.source" "${name}" \
        > "${output}/${name}.mounts" 2> "${output}/${name}.prepare.log"
}

run() {
    local name="$1" overlay="$2" status=0 mount
    shift 2
    local volumes=(-v /capstor:/capstor:ro -v "${recipe}:${recipe}:ro" -v "${output}:${output}")
    while IFS= read -r mount; do
        volumes+=(-v "${mount}")
    done < "${output}/${overlay}.mounts"

    local command=("${pc[@]}" run --pull=never --network=none --cgroups=disabled --rm \
        --entrypoint bash --device nvidia.com/gpu=0 \
        --security-opt label=disable --ipc=host "${volumes[@]}" \
        -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e CUDA_VISIBLE_DEVICES=0 \
        -e "XDG_CACHE_HOME=${output}/${name}-cache" -e "VLLM_CACHE_ROOT=${output}/${name}-cache/vllm" \
        "${image}" -c '
        set -euo pipefail
        python3 - <<PY
import torch
import transformers
import vllm
print("gpu", torch.cuda.get_device_name(0))
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
from vllm.model_executor.models.apertus_mm import Apertus1p5ForConditionalGeneration
print(Apertus1p5ForConditionalGeneration.__name__)
PY
        exec python3 "$@"
    ' bash "${recipe}/check-apertus-dspark.py" "${target}" "${draft}" --k 3 "$@")
    printf '%q ' "${command[@]}" > "${output}/${name}.command"
    printf '\n' >> "${output}/${name}.command"
    echo "Running ${name} on the frozen 8B target"
    "${command[@]}" > "${output}/${name}.log" 2>&1 || status=$?
    printf '%s\n' "${status}" > "${output}/${name}.exit"
    return "${status}"
}

prepare model-pr
prepare loader-patch
run model-pr model-pr || true
run loader-patch loader-patch --capture-dir "${output}/loader-patch"
run loader-patch-restart loader-patch --capture-dir "${output}/loader-patch-restart"
run plain loader-patch --plain --capture-dir "${output}/plain"
run plain-restart loader-patch --plain --capture-dir "${output}/plain-restart"
