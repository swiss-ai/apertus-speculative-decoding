#!/usr/bin/env bash
# Submit one block of the 70B DSpark k-grid (run-block.py block) on one 4-GPU node.
# Run on a Clariden login node from a clean checkout on /iopsstor (the container
# mounts /iopsstor and /capstor, not /users), after run-block.py prepare:
#   experiments/system-70b/dspark-kgrid/submit-block.sh CAMPAIGN BLOCK
# Smoke (debug partition; hashes image, target and drafter first, for later reuse):
#   KGRID_PREFLIGHT=1 KGRID_PARTITION=debug KGRID_TIME=01:30:00 \
#     experiments/system-70b/dspark-kgrid/submit-block.sh SMOKE_CAMPAIGN 1
# Only submits; VALIDATE_ONLY=1 writes the job script without submitting.
set -euo pipefail

CODE="$(cd "$(dirname "$0")/../../.." && pwd)"
CAMPAIGN="$(cd "${1:?usage: submit-block.sh CAMPAIGN BLOCK}" && pwd)"
BLOCK="${2:?usage: submit-block.sh CAMPAIGN BLOCK}"
PARTITION="${KGRID_PARTITION:-normal}"
TIME_LIMIT="${KGRID_TIME:-12:00:00}"
ACCOUNT="${KGRID_ACCOUNT:-d_research_serving}"
PREFLIGHT="${KGRID_PREFLIGHT:-0}"
CACHE_BASE="${KGRID_CACHE:-/iopsstor/scratch/cscs/${USER}/apertus-70b-kgrid/cache}"

case "${CODE}" in
  /iopsstor/* | /capstor/*) ;;
  *) echo "run from a checkout on /iopsstor or /capstor; the container lacks ${CODE}" >&2; exit 2 ;;
esac
test -f "${CAMPAIGN}/campaign.json" || { echo "run run-block.py prepare first" >&2; exit 2; }
if [ "${PREFLIGHT}" != "1" ] && [ ! -f "${CAMPAIGN}/preflight.json" ]; then
  echo "no ${CAMPAIGN}/preflight.json: prepare --preflight or KGRID_PREFLIGHT=1" >&2
  exit 2
fi
if [ -e "${CAMPAIGN}/block-${BLOCK}" ]; then
  echo "${CAMPAIGN}/block-${BLOCK} exists; never overwrite a block" >&2
  exit 2
fi
if [ -n "$(git -C "${CODE}" status --porcelain --untracked-files=no)" ]; then
  echo "tracked changes in ${CODE}; commit and sync first" >&2
  exit 2
fi
if [ -f "${CODE}/REVISION" ]; then
  # An archive checkout (the cluster cannot fetch the history): the source commit is
  # REVISION, and every shipped file must still match SOURCE_MANIFEST.
  (cd "${CODE}" && sha256sum --quiet -c SOURCE_MANIFEST) || { echo "SOURCE_MANIFEST mismatch" >&2; exit 2; }
  BRANCH="$(cat "${CODE}/SOURCE_BRANCH")"
  REVISION="$(cat "${CODE}/REVISION")"
else
  BRANCH="$(git -C "${CODE}" branch --show-current)"
  REVISION="$(git -C "${CODE}" rev-parse HEAD)"
fi
RUNNER="${CODE}/experiments/system-70b/dspark-kgrid/run-block.py"
ENVIRONMENT="${CAMPAIGN}/environment.toml"
CACHE="${CACHE_BASE}/$(basename "${CAMPAIGN}")/block-${BLOCK}"

# Outside the block-* names: report-k-headline.py reads every block-* entry as a block.
LAUNCH="${CAMPAIGN}/launch/block-${BLOCK}"
mkdir -p "${CAMPAIGN}/launch"
mkdir "${LAUNCH}"
cat > "${LAUNCH}/job.sh" <<JOB
#!/bin/bash
#SBATCH --job-name=kgrid70b-b${BLOCK}
#SBATCH --account=${ACCOUNT}
#SBATCH --partition=${PARTITION}
#SBATCH --time=${TIME_LIMIT}
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=${LAUNCH}/job.out
set -euo pipefail
echo "job=\${SLURM_JOB_ID} nodes=\${SLURM_JOB_NODELIST} started=\$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${LAUNCH}/slurm.txt"
srun --overlap --nodes=1 --ntasks=1 nvidia-smi \\
  --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw,clocks.sm \\
  --format=csv,noheader,nounits -lms 1000 > "${LAUNCH}/gpu.csv" 2> /dev/null &
SAMPLER=\$!
CACHE="${CACHE}-\${SLURM_JOB_ID}"
mkdir -p "\${CACHE}"
if [ "${PREFLIGHT}" = "1" ]; then
  # Image, target and drafter hashes before any timing (reused by later campaigns).
  srun --overlap --nodes=1 --ntasks=1 --cpus-per-task=64 --environment="${ENVIRONMENT}" \\
    env PYTHONNOUSERSITE=1 python3 "${RUNNER}" preflight --output "${CAMPAIGN}/preflight.json" \\
    || status=\$?
fi
# Extend the image's PYTHONPATH (it carries /workspace/vllm), never replace it.
if [ -z "\${status:-}" ]; then
  srun --overlap --nodes=1 --ntasks=1 --cpus-per-task=64 --environment="${ENVIRONMENT}" \\
    env PYTHONNOUSERSITE=1 KGRID_BRANCH="${BRANCH}" KGRID_REVISION="${REVISION}" \\
    SWEEP_CACHE_ROOT="\${CACHE}/vllm" TRITON_CACHE_DIR="\${CACHE}/triton" \\
    FLASHINFER_WORKSPACE_BASE="\${CACHE}/flashinfer" XDG_CACHE_HOME="\${CACHE}/xdg" \\
    CUDA_CACHE_PATH="\${CACHE}/cuda" bash -c \\
    'export PYTHONPATH="${CODE}/src:\${PYTHONPATH:-}"; exec python3 "${RUNNER}" block --campaign "${CAMPAIGN}" --block ${BLOCK}' \\
    || status=\$?
fi
kill \${SAMPLER} 2> /dev/null || true
exit \${status:-0}
JOB
{
  printf '%s\n' "branch=${BRANCH}" "revision=${REVISION}" \
    "checkout=${CODE}" "checkout_commit=$(git -C "${CODE}" rev-parse HEAD)" \
    "campaign=${CAMPAIGN}" "block=${BLOCK}" \
    "account=${ACCOUNT}" "partition=${PARTITION}" "time=${TIME_LIMIT}" "preflight=${PREFLIGHT}" \
    "cache=${CACHE}-<job>"
  printf 'submit: '; printf '%q ' "$0" "$@"; echo
} > "${LAUNCH}/launch.txt"
if [ "${VALIDATE_ONLY:-0}" = "1" ]; then
  echo "validate_only=1; job script in ${LAUNCH}/job.sh"
  exit 0
fi
JOB="$(sbatch --parsable --comment "dspark70b-kgrid" "${LAUNCH}/job.sh")"
echo "job=${JOB}" >> "${LAUNCH}/launch.txt"
echo "job=${JOB} block=${BLOCK} launch=${LAUNCH}"
