#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --no-requeue

set -euo pipefail
umask 077
repo="${1:?pinned code checkout}"
revision="${2:?pinned commit}"
campaign="${3:?campaign directory}"
out="${4:?new attempt directory}"
shift 4
runner="${repo}/experiments/system-8b/dspark-paired/run.py"
if [[ "$(git -C "${repo}" rev-parse HEAD)" != "${revision}" ]] ||
   [[ -n "$(git -C "${repo}" status --porcelain --untracked-files=no)" ]]; then
    echo "checkout is not the clean pinned revision: ${revision}" >&2
    exit 1
fi
printf '%q ' "$0" "${repo}" "${revision}" "${campaign}" "${out}" "$@" > "${out}/slurm-command.txt"
printf '\n' >> "${out}/slurm-command.txt"
cp "${campaign}/environment.toml" "${out}/environment.toml"
srun --nodes=1 --ntasks=1 --environment="${out}/environment.toml" \
    env CAMPAIGN_REVISION="${revision}" bash -c '
        export PYTHONPATH="$1/src:${PYTHONPATH:-}"
        exec python3 "${@:2}"
    ' bash "${repo}" "${runner}" "${campaign}" "${out}" "$@"
