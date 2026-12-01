#!/usr/bin/env bash
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH --time=00:10:00

set -euo pipefail
umask 077

repo="${1:?reference code checkout}"
source="${2:?diagnostic source archive}"
reference="${3:?private 8B reference run}"
output="${4:?fresh output directory}"
runtime_env="${reference}.environment.toml"

test "$(git -C "${repo}" rev-parse HEAD)" = 2b85e5e0ced17720d251b77154e4eb7bf8cafd80
state="${output}.source"
mkdir "${state}"
cp "${source}" "${state}/diagnostic.tar"
git get-tar-commit-id < "${state}/diagnostic.tar" > "${state}/git-revision.txt"
sha256sum -c "${reference}.image.sha256" > "${state}/image-verification.txt"
tar --extract --file "${state}/diagnostic.tar" --directory "${state}" \
    serving/release/trace-dspark-greedy.py
sha256sum "${state}/serving/release/trace-dspark-greedy.py" > "${state}/diagnostic.sha256"
printf 'job=%s nodes=%s\n' "${SLURM_JOB_ID}" "${SLURM_JOB_NODELIST}" > "${state}/slurm.txt"
cp "${runtime_env}" "${state}/environment.toml"
srun --nodes=1 --ntasks=1 --environment="${runtime_env}" bash -c '
    export PYTHONPATH="$1/src:${PYTHONPATH:-}"
    exec python3 "$2" "$3" "$4"
' bash "${repo}" "${state}/serving/release/trace-dspark-greedy.py" "${reference}" "${output}"
