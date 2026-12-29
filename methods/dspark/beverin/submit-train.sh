#!/usr/bin/env bash
# Submit DSpark 70B training on Beverin (MI300A), the counterpart of
# methods/dspark/train/submit-train.sh on Clariden. Run on the Beverin login
# node from the repository copy:
#   RUN_ID=opb-thinkoff-16n-beverin NODES=16 [CHAIN=3] [TIME=24:00:00] \
#     methods/dspark/beverin/submit-train.sh
# Same train-node.sh, recipe and data as Clariden's 16-node run; Beverin
# specifics: the vLLM 0.31 ROCm image + apertus15_text plugin (PY_PRELUDE),
# stock vLLM server flags, ROCR_VISIBLE_DEVICES unset (env.sh), runs under
# beverin-feasibility/runs, 24 h links (mi300 limit), and a 10 s memory log
# per node (GPUs and host share one ~501 GB pool on MI300A).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
WORK="${WORK:-/iopsstor/scratch/cscs/${USER}/beverin-feasibility}"
: "${RUN_ID:?set RUN_ID}"
NODES="${NODES:-16}"
TIME="${TIME:-24:00:00}"
CHAIN="${CHAIN:-1}"
LOG_ROOT="${WORK}/logs"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
if [[ "${DSPARK_TEN_EPOCH:-0}" == 1 && -n "${DSPARK_TEN_PREVIOUS:-}" ]]; then
  STAMP="after-${DSPARK_TEN_PREVIOUS}-${STAMP}"
  if [[ -n "${DSPARK_TEN_REFUSED:-}" ]]; then
    STAMP="retry-${DSPARK_TEN_REFUSED}-${STAMP}"
  fi
fi
mkdir -p "${LOG_ROOT}"
# ALPS is opt-in so historical launches keep the old image and checkpoint cadence.
SRUN_NETWORK=""
# shellcheck disable=SC1091
. "${REPO_ROOT}/methods/dspark/beverin/alps_image.sh"
if [ "${BEVERIN_ALPS:-0}" = 1 ]; then
  EDF="${EDF:-${REPO_ROOT}/methods/dspark/beverin/env-vllm-alps.toml}"
  CKPT_FREQ="${CKPT_FREQ:-0.015625}"
  export BEVERIN_ALPS=1
  export BEVERIN_CHECKPOINT_RING="${BEVERIN_CHECKPOINT_RING:-1}"
  export BEVERIN_ROLLBACK="${BEVERIN_ROLLBACK:-1}"
  export DSPARK_CXI_EAGER="${DSPARK_CXI_EAGER:-1}"
  export BEVERIN_MILESTONE_INTERVAL="${BEVERIN_MILESTONE_INTERVAL:-512}"
  export BEVERIN_RING_KEEP="${BEVERIN_RING_KEEP:-2}"
  SRUN_NETWORK="--network=disable_rdzv_get"
  image_in_edf="$(sed -n 's|^image = "\(.*\)"|\1|p' "${EDF}")"
  if [ "${image_in_edf}" != "${ALPS_SQUASHFS}" ]; then
    echo "EDF image is not the pinned ALPS squashfs: ${image_in_edf}" >&2
    exit 1
  fi
else
  EDF="${EDF:-${REPO_ROOT}/methods/dspark/beverin/env-vllm031.toml}"
  CKPT_FREQ="${CKPT_FREQ:-0.0625}"
fi

# Clariden 16-node settings (opb-thinkoff-16n), overridable for pilots.
export DSPARK_DIR="${WORK}" SPECULATORS="${SPECULATORS:-${WORK}/speculators}"
export SIDE_DEPS="${SIDE_DEPS:-${WORK}/py312/pydeps}"
export DATA="${DATA:-/iopsstor/scratch/cscs/${USER}/apertus-dspark70b/data}"
export RUN_ID NODES SEQ="${SEQ:-8192}" ANCHORS="${ANCHORS:-512}" LR="${LR:-6e-4}" EPOCHS="${EPOCHS:-10}"
export CKPT_FREQ DSPARK_DTENSOR_ALLGATHER="${DSPARK_DTENSOR_ALLGATHER:-1}"
export LAYERS="${LAYERS:-1 20 39 58 77}"
export EXTRACT_MEM="${EXTRACT_MEM:-0.62}" EXTRACT_FLAGS="${EXTRACT_FLAGS-}"
export PY_PRELUDE="${REPO_ROOT}/methods/dspark/beverin/apertus15_run.py"

pass_env() {
  local v
  for v in DSPARK_DIR SPECULATORS SIDE_DEPS DATA RUN_ID NODES SEQ ANCHORS LR EPOCHS CKPT_FREQ DSPARK_DTENSOR_ALLGATHER \
           LAYERS EXTRACT_MEM EXTRACT_FLAGS PY_PRELUDE MAX_STEPS MAX_ATTEMPTS WORKERS PREFETCH STALL_MINUTES \
           PYTORCH_HIP_ALLOC_CONF BEVERIN_REDUCE_DTYPE BEVERIN_SEGMENT_STEPS BEVERIN_PILOT_RESUME \
           BEVERIN_EMPTY_CACHE_ON_SAVE BEVERIN_PROFILE_STEPS BEVERIN_NCCL_PROTO \
           BEVERIN_NCCL_MIN_NCHANNELS BEVERIN_NCCL_NCHANNELS_PER_NET_PEER BEVERIN_FI_MR_CACHE_MONITOR \
           NCCL_DEBUG NCCL_DEBUG_SUBSYS DATA_PROVENANCE EXTRACT_START_ATTEMPTS EXTRACT_HEALTH_SECONDS BEVERIN_BLAS_BACKEND \
           BEVERIN_SINGLE_EPOCH BEVERIN_EXPECTED_EPOCH_STEPS BEVERIN_CHECK_ACTIVATIONS \
           BEVERIN_CAPTURE_BAD_BATCH BEVERIN_ALPS BEVERIN_CHECKPOINT_RING BEVERIN_ROLLBACK \
           BEVERIN_FAULT_INJECT BEVERIN_FAULT_STEP BEVERIN_FAULT_CORRUPT_WRITE \
           BEVERIN_MILESTONE_INTERVAL BEVERIN_RING_KEEP BEVERIN_DISABLE_INTERRUPT_SAVE \
           DSPARK_CXI_EAGER TARGET_MODEL DSPARK_TRAIN_PACKS TRAIN_DATA_RATIO \
           DSPARK_TEN_EPOCH DSPARK_TEN_PILOT DSPARK_TEN_PAYLOAD \
           DSPARK_TEN_PREVIOUS DSPARK_TEN_FROM DSPARK_TEN_SCAN DSPARK_TEN_FINAL_MARKER \
           DSPARK_TEN_PARENT_SCRIPT DSPARK_TEN_LAST_VALIDATION DSPARK_TEN_REFUSED \
           DSPARK_TEN_PENDING_SCRIPT; do
    if [ -n "${!v+x}" ]; then printf 'export %s=%q\n' "${v}" "${!v}"; fi
  done
}

IFS=: read -r th tm ts <<< "${TIME}"
LIMIT_S=$(( 10#${th} * 3600 + 10#${tm} * 60 + 10#${ts} ))
SCRIPT="${LOG_ROOT}/submit-train-${RUN_ID}-${STAMP}.sbatch"
cat > "${SCRIPT}" <<SBATCH
#!/bin/bash
#SBATCH --job-name=dspark-70b-${RUN_ID}
#SBATCH --account=infra01
#SBATCH --partition=mi300
#SBATCH --time=${TIME}
#SBATCH --nodes=${NODES}
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --chdir=${REPO_ROOT}
#SBATCH --output=${LOG_ROOT}/%x-%j.out
set -euo pipefail
export REPO_ROOT=${REPO_ROOT}
$(pass_env)
JOB_T0=\$(date +%s)
echo "START \$(date -u -Iseconds) job=\${SLURM_JOB_ID} nodes=\${SLURM_JOB_NODELIST} edf=${EDF}"
cat "\${REPO_ROOT}/REVISION" 2> /dev/null || true
export WORK=${WORK}
if [[ "\${DSPARK_TEN_EPOCH:-0}" == 1 ]]; then
  [[ "\${SLURM_JOB_NUM_NODES}" == 16 ]]
  python3 "\${REPO_ROOT}/methods/dspark/train/thinking-on/ten_preflight.py" source
  if [[ "\${DSPARK_TEN_PILOT}" == 1 ]]; then
    [[ ! -e "\${WORK}/runs/\${RUN_ID}" ]]
  elif [[ -n "\${DSPARK_TEN_FINAL_MARKER:-}" ]]; then
    python3 "\${REPO_ROOT}/methods/dspark/train/thinking-on/ten_preflight.py" validate-final
  else
    if [[ -n "\${DSPARK_TEN_PARENT_SCRIPT:-}" ]]; then
      resolved=\$(python3 "\${REPO_ROOT}/methods/dspark/train/thinking-on/ten_dependency.py" resolve)
      read -r DSPARK_TEN_FROM DSPARK_TEN_SCAN <<< "\${resolved}"
      export DSPARK_TEN_FROM DSPARK_TEN_SCAN
    fi
    python3 "\${REPO_ROOT}/methods/dspark/train/thinking-on/ten_preflight.py" resume --hash
  fi
fi
# Scratch cleanup deletes files that look idle. Python imports only stat the
# .py sources (the cached .pyc is read instead), so the code trees never look
# used: 275 files went on 2026-11-08 and 79 on 2026-11-19 from the speculators
# checkout. Refresh every code file's times at each job start.
for code_dir in "\${REPO_ROOT}" "\${SPECULATORS:-}" "\${SIDE_DEPS:-}"; do
  [ -d "\${code_dir}" ] && find "\${code_dir}" -path '*/.git' -prune -o -type f -exec touch -c {} +
done
if [ -n "\${SPECULATORS:-}" ] && [ -n "\$(git -C "\${SPECULATORS}" ls-files --deleted 2> /dev/null | head -1)" ]; then
  echo "speculators checkout is missing tracked files (scratch cleanup?):" >&2
  git -C "\${SPECULATORS}" ls-files --deleted | head -20 >&2
  exit 1
fi
export BEVERIN_DEPLOYMENT="\${WORK}/runs/\${RUN_ID}/deployments/\${SLURM_JOB_ID}"
mkdir -p "\${BEVERIN_DEPLOYMENT}"
cp "\$0" "\${BEVERIN_DEPLOYMENT}/launch.sbatch"
cp "${EDF}" "\${BEVERIN_DEPLOYMENT}/environment.toml"
cp "\${REPO_ROOT}/REVISION" "\${BEVERIN_DEPLOYMENT}/repo-revision.txt"
scontrol show job "\${SLURM_JOB_ID}" > "\${BEVERIN_DEPLOYMENT}/slurm-job.txt"
git -C "\${SPECULATORS}" rev-parse HEAD > "\${BEVERIN_DEPLOYMENT}/speculators-revision.txt"
git -C "\${SPECULATORS}" diff HEAD > "\${BEVERIN_DEPLOYMENT}/speculators.patch"
sha256sum "\${DATA}/state.json" "\${DATA}/dataset_info.json" > "\${BEVERIN_DEPLOYMENT}/dataset-metadata.sha256"
if [ -n "\${DATA_PROVENANCE:-}" ]; then
  cp -r "\${DATA_PROVENANCE}" "\${BEVERIN_DEPLOYMENT}/data-provenance"
fi
python3 "\${REPO_ROOT}/methods/dspark/beverin/audit_train.py" start \\
  --work "\${WORK}" --run-id "\${RUN_ID}" --job-id "\${SLURM_JOB_ID}"
if [ "\${BEVERIN_SINGLE_EPOCH:-0}" = 1 ]; then
  guard_rc=0
  python3 "\${REPO_ROOT}/methods/dspark/beverin/single_epoch.py" \\
    --checkpoints "\${WORK}/runs/\${RUN_ID}/checkpoints" \\
    --expected-steps "\${BEVERIN_EXPECTED_EPOCH_STEPS}" || guard_rc=\$?
  if [ "\${guard_rc}" = 0 ]; then
    python3 "\${REPO_ROOT}/methods/dspark/beverin/audit_train.py" finish \\
      --work "\${WORK}" --run-id "\${RUN_ID}" --job-id "\${SLURM_JOB_ID}" --completion-skip
    echo "FINISH \$(date -u -Iseconds) already trained and validated; containers skipped"
    exit 0
  fi
  [ "\${guard_rc}" = 1 ] || exit "\${guard_rc}"
fi
IMAGE_PATH="$(sed -n 's|^image = "\(.*\)"|\1|p' "${EDF}")"
if [ "${BEVERIN_ALPS:-0}" = 1 ]; then
  sha256sum "\${IMAGE_PATH}" > "\${BEVERIN_DEPLOYMENT}/container.sha256"
  got=\$(awk '{print \$1}' "\${BEVERIN_DEPLOYMENT}/container.sha256")
  if [ "\${got}" != "${ALPS_SQUASHFS_SHA256}" ]; then
    echo "ALPS image hash mismatch: \${got}" >&2
    exit 1
  fi
  echo "${ALPS_OCI}" > "\${BEVERIN_DEPLOYMENT}/image-oci.txt"
  image_hash_pid=""
else
  sha256sum "\${IMAGE_PATH}" > "\${BEVERIN_DEPLOYMENT}/container.sha256" &
  image_hash_pid=\$!
fi
# The trainer saves and exits STOP_MARGIN s before the time limit
# (speculators-deadline-stop.patch). Count from the job start: during the
# 2026-11-13 Capstor incident the image hash above took 3.5 h, which pushed
# a now-based deadline past the time limit (job 731837).
export DSPARK_STOP_AT=\$(( JOB_T0 + ${LIMIT_S} - ${STOP_MARGIN:-2400} ))
export HEAD_NODE=\$(scontrol show hostnames "\${SLURM_JOB_NODELIST}" | head -1)
rc=0
step_options=()
if [[ "\${DSPARK_TEN_EPOCH:-0}" == 1 ]]; then
  step_options+=(--kill-on-bad-exit=1)
  if [[ -n "\${DSPARK_TEN_FINAL_MARKER:-}" ]]; then
    # A timeout in the last validation can leave a verified save without an exit scan.
    # shellcheck disable=SC2086
    srun ${SRUN_NETWORK} --ntasks=1 --environment=${EDF} --export=ALL \\
      python3 "\${REPO_ROOT}/methods/dspark/beverin/scan_checkpoint.py" \\
      --checkpoint "\${WORK}/runs/\${RUN_ID}/checkpoints/0" \\
      --output "\${BEVERIN_DEPLOYMENT}/before-validation-scan.json" --hash
  fi
fi
# shellcheck disable=SC2086
srun ${SRUN_NETWORK} "\${step_options[@]}" --ntasks-per-node=1 --environment=${EDF} --export=ALL \\
  bash "\${REPO_ROOT}/methods/dspark/beverin/train-node.sh" || rc=\$?
if [ -n "\${image_hash_pid}" ]; then wait "\${image_hash_pid}"; fi
if [ "${BEVERIN_POST_SCAN:-0}" = 1 ] && [ "\${rc}" = 0 ]; then
  # shellcheck disable=SC2086
  srun ${SRUN_NETWORK} --ntasks=1 --environment=${EDF} --export=ALL \\
    python3 "\${REPO_ROOT}/methods/dspark/beverin/scan_checkpoint.py" \\
    --checkpoint "\${WORK}/runs/\${RUN_ID}/checkpoints/0" \\
    --output "\${BEVERIN_DEPLOYMENT}/finiteness-scan.json" --hash || rc=\$?
fi
if [ -n "${BEVERIN_STABLE_STEP:-}" ] && [ "\${rc}" = 0 ]; then
  stable="\${WORK}/runs/\${RUN_ID}/stable/step-${BEVERIN_STABLE_STEP:-}"
  if [ ! -e "\${stable}" ]; then
    mkdir -p "\${WORK}/runs/\${RUN_ID}/stable"
    cp -a "\${WORK}/runs/\${RUN_ID}/checkpoints/0" "\${stable}"
    echo "STABLE_CHECKPOINT \${stable}"
  fi
fi
audit_rc=0
python3 "\${REPO_ROOT}/methods/dspark/beverin/audit_train.py" finish \\
  --work "\${WORK}" --run-id "\${RUN_ID}" --job-id "\${SLURM_JOB_ID}" --return-code "\${rc}" || audit_rc=\$?
[ "\${rc}" != 0 ] || rc=\${audit_rc}
echo "FINISH \$(date -u -Iseconds) rc=\${rc}"
exit "\${rc}"
SBATCH

dep="${DEPENDENCY:-}"
for i in $(seq 1 "${CHAIN}"); do
  # shellcheck disable=SC2086
  id="$(sbatch --parsable ${dep:+--dependency=${dep}} ${SBATCH_EXTRA:-} "${SCRIPT}")"
  echo "submitted ${id} (${i}/${CHAIN}) ${SCRIPT}"
  dep="afterany:${id}"
done
