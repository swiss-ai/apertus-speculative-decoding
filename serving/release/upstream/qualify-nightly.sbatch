#!/usr/bin/env bash
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --no-requeue

set -euo pipefail
umask 077

environment="${1:?resolved Pyxis environment}"
image_receipt="${2:?sha256sum receipt for the nightly squashfs}"
script="${3:?real-checkpoint regression script}"
target="${4:?pinned 8B target}"
draft="${5:?frozen 8B off DSpark head}"
output="${6:?new results directory}"
mkdir "${output}"
sha256sum -c "${image_receipt}" > "${output}/image-verification.txt"
sha256sum "${script}" > "${output}/regression-script.sha256"
cp "${environment}" "${output}/environment.toml"
printf 'job=%s nodes=%s\n' "${SLURM_JOB_ID}" "${SLURM_JOB_NODELIST}" > "${output}/slurm.txt"
srun --nodes=1 --ntasks=1 --environment="${environment}" bash -c '
    set -euo pipefail
    export CUDA_VISIBLE_DEVICES=0
    python3 - <<PY
import transformers
import vllm
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
from vllm.model_executor.models.apertus_mm import Apertus1p5ForConditionalGeneration
print(Apertus1p5ForConditionalGeneration.__name__)
PY
    exec python3 "$1" "$2" "$3" --k 3
' bash "${script}" "${target}" "${draft}" > "${output}/result.log" 2>&1
