#!/usr/bin/env bash
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --no-requeue

set -euo pipefail
umask 077

repo="${1:?path to verified release checkout}"
environment="${2:?path to resolved container environment}"
stage="${3:?8b or 70b}"
output="${4:?new results directory}"
shift 4
expected_image_sha=f5fc017ff794fa8d80b73dd9a788028a1872dbfc2e21c0de043fb7738c11a0b5
image="$(sed -n 's|^image = "\(.*\)"$|\1|p' "${environment}")"
sha256sum "${image}" > "${output}.image.sha256"
if ! grep -q "^${expected_image_sha} " "${output}.image.sha256"; then
    echo "pinned Clariden image digest mismatch" >&2
    exit 1
fi
{
    git -C "${repo}" rev-parse HEAD
    git -C "${repo}" branch --show-current
    git -C "${repo}" status --porcelain --untracked-files=no
    printf 'job=%s nodes=%s\n' "${SLURM_JOB_ID}" "${SLURM_JOB_NODELIST}"
    printf '%q ' "$0" "${repo}" "${environment}" "${stage}" "${output}" "$@"
    echo
} > "${output}.provenance.txt"
cp "${environment}" "${output}.environment.toml"
srun --nodes=1 --ntasks=1 --environment="${environment}" bash -c '
    export PYTHONPATH="$1/src:${PYTHONPATH:-}"
    exec python3 "$1/serving/release/qualify-dspark.py" "${@:2}"
' bash "${repo}" "${stage}" "${output}" "$@"
