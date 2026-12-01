#!/usr/bin/env bash
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:25:00
#SBATCH --no-requeue

set -euo pipefail
umask 077

image_receipt="${1:?sha256sum receipt for the nightly squashfs}"
recipe="${2:?verified serving/release/upstream directory}"
wrapper="${3:?pinned Apertus model PR source}"
target="${4:?pinned 8B target}"
draft="${5:?frozen 8B off DSpark head}"
output="${6:?new results directory}"
script="${recipe}/check-apertus-dspark.py"
mkdir "${output}"
printf 'job=%s nodes=%s\n' "${SLURM_JOB_ID}" "${SLURM_JOB_NODELIST}" > "${output}/slurm.txt"
printf '%q ' "$0" "$@" > "${output}/command.txt"
printf '\n' >> "${output}/command.txt"
sha256sum -c "${image_receipt}" > "${output}/image-verification.txt"
sha256sum "${recipe}"/{check-apertus-dspark.py,prepare-nightly-overlay.sh,vllm-apertus-dspark-loader.patch} \
    "${wrapper}" > "${output}/sources.sha256"
read -r _ image < "${image_receipt}"
test "$(cat "${target}/.revision")" = a411d838600baf0e3635a3daf66fb7c55fc97bb6
printf '%s  %s\n' \
    7da65275c084673689a3afd1c36f4f131c9aa64f6959caf53ff95c1d733b3498 "${draft}/config.json" \
    002d1167be0cd49f0e3ecb04bb0978552936f04567d0ab7c7f5f2180b03eb56a "${draft}/model.safetensors" \
    | sha256sum -c - > "${output}/head-verification.txt"
sha256sum "${target}"/{.revision,config.json,chat_template.jinja} > "${output}/target.sha256"

prepare() {
    local name="$1" mounts="${output}/$1.mounts" overlay="${output}/$1.source"
    bash "${recipe}/prepare-nightly-overlay.sh" "${image}" "${wrapper}" "${overlay}" "${name}" \
        > "${mounts}" 2> "${output}/${name}.prepare.log"
    python3 - "${mounts}" "${image}" "${output}" <<'PY' > "${output}/${name}.toml"
import json
from pathlib import Path
import sys

mounts, image, output = sys.argv[1:]
print("image = " + json.dumps(image))
print("mounts = " + json.dumps(["/capstor", "/iopsstor", "/users", *Path(mounts).read_text().splitlines()]))
print("workdir = " + json.dumps(output))
PY
}

run() {
    local name="$1" status=0
    srun --nodes=1 --ntasks=1 --environment="${output}/${name}.toml" bash -c '
        set -euo pipefail
        export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
        export XDG_CACHE_HOME="$4" VLLM_CACHE_ROOT="$4/vllm"
        python3 - <<PY
import transformers
import vllm
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
from vllm.model_executor.models.apertus_mm import Apertus1p5ForConditionalGeneration
print(Apertus1p5ForConditionalGeneration.__name__)
PY
        exec python3 "$1" "$2" "$3" --k 3
    ' bash "${script}" "${target}" "${draft}" "${output}/${name}-cache" \
        > "${output}/${name}.log" 2>&1 || status=$?
    printf '%s\n' "${status}" > "${output}/${name}.exit"
    return "${status}"
}

prepare model-pr
prepare loader-patch
run model-pr || true
run loader-patch
