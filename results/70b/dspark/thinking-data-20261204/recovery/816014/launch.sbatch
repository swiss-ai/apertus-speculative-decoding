#!/bin/bash
#SBATCH --job-name=dspark-70b-opb70b-dec04-on-only
#SBATCH --account=infra01
#SBATCH --partition=mi300
#SBATCH --time=10:00:00
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --chdir=/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-thinking-dec04/src/63a042b8aec786ad30023c0839c4ae05b47745df
#SBATCH --output=/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04/training/logs/%x-%j.out
set -euo pipefail
export REPO_ROOT=/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-thinking-dec04/src/63a042b8aec786ad30023c0839c4ae05b47745df
export DSPARK_DIR=/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04/training
export SPECULATORS=/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-thinking-dec04/trainer-7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00
export SIDE_DEPS=/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-thinking-dec04/trainer-deps
export DATA=/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04/matched/on-only
export RUN_ID=opb70b-dec04-on-only
export NODES=16
export SEQ=8192
export ANCHORS=512
export LR=6e-4
export EPOCHS=1
export CKPT_FREQ=0.0078125
export DSPARK_DTENSOR_ALLGATHER=1
export LAYERS=1\ 20\ 39\ 58\ 77
export EXTRACT_MEM=0.62
export EXTRACT_FLAGS=--api-server-count\ 1\ --renderer-num-workers\ 1
export PY_PRELUDE=/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-thinking-dec04/src/63a042b8aec786ad30023c0839c4ae05b47745df/methods/dspark/beverin/apertus15_run.py
export MAX_ATTEMPTS=1
export WORKERS=1
export PREFETCH=1
export BEVERIN_EMPTY_CACHE_ON_SAVE=1
export NCCL_DEBUG=WARN
export DATA_PROVENANCE=/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04/training/data-provenance-on-only
export EXTRACT_START_ATTEMPTS=1
export EXTRACT_HEALTH_SECONDS=7200
export BEVERIN_BLAS_BACKEND=cublas
export BEVERIN_SINGLE_EPOCH=1
export BEVERIN_EXPECTED_EPOCH_STEPS=11257
export BEVERIN_CHECK_ACTIVATIONS=1
export BEVERIN_VALIDATION_SCAN=/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04/training/runs/opb70b-dec04-on-only/deployments/scan-816012/finiteness-scan.json
export BEVERIN_VALIDATION_SCAN_SHA256=1b0ad3770b882d4c364c1469f748d805e651bc0209c464f744ba65dfdd92c437
export BEVERIN_CAPTURE_BAD_BATCH=1
export BEVERIN_ALPS=1
export BEVERIN_CHECKPOINT_RING=1
export BEVERIN_ROLLBACK=0
export BEVERIN_MILESTONE_INTERVAL=4096
export BEVERIN_RING_KEEP=2
export BEVERIN_DISABLE_INTERRUPT_SAVE=1
export DSPARK_CXI_EAGER=1
export DSPARK_TRAIN_PACKS=/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04/matched/on-only/training-packs.npz
export TRAIN_DATA_RATIO=0.8336774347316372
JOB_T0=$(date +%s)
echo "START $(date -u -Iseconds) job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST} edf=/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-thinking-dec04/src/63a042b8aec786ad30023c0839c4ae05b47745df/methods/dspark/beverin/env-vllm-alps.toml"
cat "${REPO_ROOT}/REVISION" 2> /dev/null || true
export WORK=/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04/training
# Scratch cleanup deletes files that look idle. Python imports only stat the
# .py sources (the cached .pyc is read instead), so the code trees never look
# used: 275 files went on 2026-11-08 and 79 on 2026-11-19 from the speculators
# checkout. Refresh every code file's times at each job start.
for code_dir in "${REPO_ROOT}" "${SPECULATORS:-}" "${SIDE_DEPS:-}"; do
  [ -d "${code_dir}" ] && find "${code_dir}" -path '*/.git' -prune -o -type f -exec touch -c {} +
done
if [ -n "${SPECULATORS:-}" ] && [ -n "$(git -C "${SPECULATORS}" ls-files --deleted 2> /dev/null | head -1)" ]; then
  echo "speculators checkout is missing tracked files (scratch cleanup?):" >&2
  git -C "${SPECULATORS}" ls-files --deleted | head -20 >&2
  exit 1
fi
export BEVERIN_DEPLOYMENT="${WORK}/runs/${RUN_ID}/deployments/${SLURM_JOB_ID}"
mkdir -p "${BEVERIN_DEPLOYMENT}"
cp "$0" "${BEVERIN_DEPLOYMENT}/launch.sbatch"
cp "/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-thinking-dec04/src/63a042b8aec786ad30023c0839c4ae05b47745df/methods/dspark/beverin/env-vllm-alps.toml" "${BEVERIN_DEPLOYMENT}/environment.toml"
cp "${REPO_ROOT}/REVISION" "${BEVERIN_DEPLOYMENT}/repo-revision.txt"
scontrol show job "${SLURM_JOB_ID}" > "${BEVERIN_DEPLOYMENT}/slurm-job.txt"
git -C "${SPECULATORS}" rev-parse HEAD > "${BEVERIN_DEPLOYMENT}/speculators-revision.txt"
git -C "${SPECULATORS}" diff HEAD > "${BEVERIN_DEPLOYMENT}/speculators.patch"
sha256sum "${DATA}/state.json" "${DATA}/dataset_info.json" > "${BEVERIN_DEPLOYMENT}/dataset-metadata.sha256"
if [ -n "${DATA_PROVENANCE:-}" ]; then
  cp -r "${DATA_PROVENANCE}" "${BEVERIN_DEPLOYMENT}/data-provenance"
fi
python3 "${REPO_ROOT}/methods/dspark/beverin/audit_train.py" start \
  --work "${WORK}" --run-id "${RUN_ID}" --job-id "${SLURM_JOB_ID}"
if [ -n "${BEVERIN_VALIDATION_SCAN:-}" ]; then
  test "${BEVERIN_SINGLE_EPOCH:-0}" = 1
  cp "${BEVERIN_VALIDATION_SCAN}" "${BEVERIN_DEPLOYMENT}/validation-input-scan.json"
  export BEVERIN_VALIDATION_SCAN="${BEVERIN_DEPLOYMENT}/validation-input-scan.json"
  echo "${BEVERIN_VALIDATION_SCAN_SHA256:?}  ${BEVERIN_VALIDATION_SCAN}" | sha256sum -c -
  python3 "${REPO_ROOT}/methods/dspark/beverin/single_epoch.py" \
    --checkpoints "${WORK}/runs/${RUN_ID}/checkpoints" \
    --expected-steps "${BEVERIN_EXPECTED_EPOCH_STEPS}" --verify-scan "${BEVERIN_VALIDATION_SCAN}"
fi
if [ "${BEVERIN_SINGLE_EPOCH:-0}" = 1 ]; then
  guard_rc=0
  python3 "${REPO_ROOT}/methods/dspark/beverin/single_epoch.py" \
    --checkpoints "${WORK}/runs/${RUN_ID}/checkpoints" \
    --expected-steps "${BEVERIN_EXPECTED_EPOCH_STEPS}" || guard_rc=$?
  if [ "${guard_rc}" = 0 ]; then
    python3 "${REPO_ROOT}/methods/dspark/beverin/audit_train.py" finish \
      --work "${WORK}" --run-id "${RUN_ID}" --job-id "${SLURM_JOB_ID}" --completion-skip
    echo "FINISH $(date -u -Iseconds) already trained and validated; containers skipped"
    exit 0
  fi
  [ "${guard_rc}" = 1 ] || exit "${guard_rc}"
fi
IMAGE_PATH="/capstor/scratch/cscs/faruk_zahiragic/container-images/alps-vllm-rocm-7d95232cbc75.sqsh"
if [ "1" = 1 ]; then
  sha256sum "${IMAGE_PATH}" > "${BEVERIN_DEPLOYMENT}/container.sha256"
  got=$(awk '{print $1}' "${BEVERIN_DEPLOYMENT}/container.sha256")
  if [ "${got}" != "416216c9de21d110fbb7cb12cef90923af51e04c955d7d7dffa9786f125a4928" ]; then
    echo "ALPS image hash mismatch: ${got}" >&2
    exit 1
  fi
  echo "ghcr.io/eth-cscs/alps-extended-images/vllm-rocm@sha256:7d95232cbc7511be5672d272f7a567ea52a3c5fbd5310ce0903956f0f37b5cc7" > "${BEVERIN_DEPLOYMENT}/image-oci.txt"
  image_hash_pid=""
else
  sha256sum "${IMAGE_PATH}" > "${BEVERIN_DEPLOYMENT}/container.sha256" &
  image_hash_pid=$!
fi
# The trainer saves and exits STOP_MARGIN s before the time limit
# (speculators-deadline-stop.patch). Count from the job start: during the
# 2026-11-13 Capstor incident the image hash above took 3.5 h, which pushed
# a now-based deadline past the time limit (job 731837).
export DSPARK_STOP_AT=$(( JOB_T0 + 36000 - 2400 ))
export HEAD_NODE=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -1)
rc=0
# shellcheck disable=SC2086
srun --network=disable_rdzv_get --ntasks-per-node=1 --environment=/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-thinking-dec04/src/63a042b8aec786ad30023c0839c4ae05b47745df/methods/dspark/beverin/env-vllm-alps.toml --export=ALL \
  bash "${REPO_ROOT}/methods/dspark/beverin/train-node.sh" || rc=$?
if [ -n "${image_hash_pid}" ]; then wait "${image_hash_pid}"; fi
if [ "1" = 1 ] && [ "${rc}" = 0 ]; then
  # shellcheck disable=SC2086
  srun --network=disable_rdzv_get --ntasks=1 --environment=/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-thinking-dec04/src/63a042b8aec786ad30023c0839c4ae05b47745df/methods/dspark/beverin/env-vllm-alps.toml --export=ALL \
    python3 "${REPO_ROOT}/methods/dspark/beverin/scan_checkpoint.py" \
    --checkpoint "${WORK}/runs/${RUN_ID}/checkpoints/0" \
    --output "${BEVERIN_DEPLOYMENT}/finiteness-scan.json" --hash || rc=$?
fi
if [ -n "" ] && [ "${rc}" = 0 ]; then
  stable="${WORK}/runs/${RUN_ID}/stable/step-"
  if [ ! -e "${stable}" ]; then
    mkdir -p "${WORK}/runs/${RUN_ID}/stable"
    cp -a "${WORK}/runs/${RUN_ID}/checkpoints/0" "${stable}"
    echo "STABLE_CHECKPOINT ${stable}"
  fi
fi
audit_rc=0
python3 "${REPO_ROOT}/methods/dspark/beverin/audit_train.py" finish \
  --work "${WORK}" --run-id "${RUN_ID}" --job-id "${SLURM_JOB_ID}" --return-code "${rc}" || audit_rc=$?
[ "${rc}" != 0 ] || rc=${audit_rc}
echo "FINISH $(date -u -Iseconds) rc=${rc}"
exit "${rc}"
