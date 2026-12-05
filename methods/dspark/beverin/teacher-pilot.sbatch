#!/usr/bin/env bash
#SBATCH --account=infra01
#SBATCH --partition=mi300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH --job-name=opb70b-on-bev-pilot
set -euo pipefail
umask 007

export REPO_ROOT="${1:?versioned runtime root}" DATA="${2:?protected campaign root}"
revision="$(cat "${REPO_ROOT}/REVISION")"
out="${DATA}/pilots-beverin/${revision}"
export ENVIRONMENT="${REPO_ROOT}/methods/dspark/beverin/env-teacher-native.toml"
srun --network=disable_rdzv_get --environment="${ENVIRONMENT}" \
    bash "${REPO_ROOT}/methods/dspark/beverin/teacher-node.sh" 000 "${out}" --limit 192
