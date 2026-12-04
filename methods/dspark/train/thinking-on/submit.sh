#!/usr/bin/env bash
# Submit from a versioned source archive. All code, sbatch options, and the EDF
# are retained alongside the restricted results.
set -euo pipefail
umask 007
: "${DATA:?}" "${REPO_ROOT:?}" "${MODE:?pilot or parts}" "${REVISION:?}"
export DSPARK_DIR="/iopsstor/scratch/cscs/${USER}/apertus-70b-thinking-dec04"
export SML_ENV_DIR="${DATA}/provenance/environments"
mkdir -p "${SML_ENV_DIR}" "${DSPARK_DIR}/hf-cache"
export HF_HOME="${DSPARK_DIR}/hf-cache"
export ENVIRONMENT="$(bash "${REPO_ROOT}/serving/resolve-env.sh" "${REPO_ROOT}/methods/eagle/configs/train-env.toml")"
sed -i "s|^workdir = .*$|workdir = \"${REPO_ROOT}\"|" "${ENVIRONMENT}"
case "${MODE}" in
    pilot) opts=(--partition=debug --time=01:30:00);;
    parts)
        test -f "${DATA}/pilots/${REVISION}/READY.json"
        opts=(--partition=normal --time=12:00:00 "--array=${PARTS:-0-255}%${NODES:-8}");;
    *) exit 2;;
esac
[[ -z "${DEPENDENCY:-}" ]] || opts+=("--dependency=${DEPENDENCY}" --kill-on-invalid-dep=yes)
stamp="$(date -u +%Y%m%dT%H%M%S%N)"
script="${DATA}/provenance/${MODE}-${stamp}.sbatch"
cat > "${script}" <<SBATCH
#!/usr/bin/env bash
set -euo pipefail
export REPO_ROOT=${REPO_ROOT@Q} DATA=${DATA@Q} MODE=${MODE@Q} REVISION=${REVISION@Q}
export DSPARK_DIR=${DSPARK_DIR@Q} ENVIRONMENT=${ENVIRONMENT@Q} HF_HOME=${HF_HOME@Q}
srun -N1 -n1 -c72 --environment="${ENVIRONMENT}" bash "${REPO_ROOT}/methods/dspark/train/thinking-on/generate-part.sh"
SBATCH
cmd=(sbatch --parsable -A infra01 -N1 -n1 -c72 --gpus-per-node=4 --exclusive --no-requeue
    "--chdir=${REPO_ROOT}" "--output=${DATA}/provenance/${MODE}-%A_%a.out" "--job-name=opb70b-on-${MODE}"
    "${opts[@]}" "${script}")
printf '%q ' "${cmd[@]}" > "${script}.command"
"${cmd[@]}"
