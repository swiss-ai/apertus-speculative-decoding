#!/usr/bin/env bash
# Exactly one allocation of the fresh, 112570-update thinking-on schedule.
# The 640-step stop is a checkpoint boundary, never a trainer max-steps limit.
set -euo pipefail
umask 007
mode="${1:?check or start}"
[[ "$mode" == check || "$mode" == start ]] && [[ $# == 1 ]] || exit 2
code="$(cd "$(dirname "$0")/../../../.." && pwd)"
scripts="$code/methods/dspark/train/thinking-on"
scratch="/iopsstor/scratch/cscs/$USER/apertus-70b-thinking-dec04"
campaign=/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04
study="$campaign/ten-epoch-dec22"
plan="$code/experiments/train-70b/dspark-thinking-on-10ep-20261219"
export WORK="$study/training" RUN_ID=opb70b-on-10ep-dec22
export SPECULATORS="$scratch/trainer-7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00"
export SIDE_DEPS="$scratch/trainer-deps" DATA="$campaign/matched/on-only"
export TARGET_MODEL=/capstor/store/cscs/swissai/infra01/hf_models/models/swiss-ai/Apertus-v1.5-70B
export DSPARK_TRAIN_PACKS="$DATA/training-packs.npz"
export DATA_PROVENANCE="$WORK/data-provenance"
export DSPARK_TEN_EPOCH=1 DSPARK_TEN_PILOT=1
rev="$(cat "$code/REVISION")"
[[ "$rev" =~ ^[a-f0-9]{40}$ && "$code" == "$scratch/src/$rev" ]]
[[ "$(cat "$code/BRANCH")" == experiment/70b-thinking-ten-epoch-dec19 ]]
[[ "$USER" == faruk_zahiragic && "$(hostname -s)" == beverin-* ]]
exec 9<"$campaign/control/beverin.lock"
flock -n 9
[[ ! -e "$WORK/runs/$RUN_ID" && ! -e "$study/heads" && ! -e "$study/submission" ]]
[[ -s "$TARGET_MODEL/config.json" && -d "$SPECULATORS/.git" && -d "$SIDE_DEPS" ]]
queue="$(squeue --me --noheader --format='%j')"
if grep -Eiq '(dspark.*70b|opb70b).*([0-9]+ep|ten|on-only)' <<< "$queue"; then
  echo 'Another 70B thinking-on allocation is active' >&2
  exit 1
fi
history="$(sacct -u "$USER" -nPX -S 2026-12-21 -o JobID,JobName%100)"
if grep -Fq "dspark-70b-$RUN_ID" <<< "$history"; then
  echo 'A previous submission already exists' >&2
  exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
DSPARK_TEN_PAYLOAD="$(sha256sum "$code/PAYLOAD.sha256" | cut -d' ' -f1)"
export DSPARK_TEN_PAYLOAD
python3 "$scripts/ten_preflight.py" source
if [[ "$mode" == check ]]; then echo "READY $RUN_ID $rev"; exit 0; fi
# mkdir and the scheduler-bin receipt are both one-shot, including after SSH disconnects.
mkdir "$study/submission"
export DSPARK_SUBMIT_DIR="$study/submission" DSPARK_SUBMIT_TAG="on-ten-${rev:0:20}"
DSPARK_REAL_SBATCH="$(command -v sbatch)"
export DSPARK_REAL_SBATCH
[[ "$DSPARK_REAL_SBATCH" == /usr/bin/sbatch ]]
export PATH="$scripts/scheduler-bin:$PATH"
mkdir -p "$DATA_PROVENANCE"
cp "$DATA/../comparison.json" "$DATA/dataset-manifest.json" "$plan/schedule.json" \
   "$code/BRANCH" "$code/REVISION" "$code/PAYLOAD.sha256" "$DATA_PROVENANCE/"
printf 'bash %q start\n' "$scripts/launch-ten.sh" > "$DSPARK_SUBMIT_DIR/submit.cmd"
# Eliminate inherited debug, validation, scheduler, and retry overrides before sbatch.
for key in $(compgen -e); do
    case "$key" in
        BEVERIN_*|SBATCH_*|SLURM_*|DSPARK_FAULT_*|MAX_STEPS|CHECK_ROWS|GRAD_CKPT|DEPENDENCY|\
        TRAIN_GPUS|EXTRACT_GPUS|EXTRACT_EAGER|EDF|EXTRA_PYTHONPATH|PYTHONPATH|STALL_MINUTES)
            unset "$key" ;;
    esac
done
export NODES=16 SEQ=8192 ANCHORS=512 EPOCHS=10 LR=3e-4 LAYERS='1 20 39 58 77'
export TRAIN_DATA_RATIO=0.8336774347316372
export BEVERIN_ALPS=1 BEVERIN_SINGLE_EPOCH=0 BEVERIN_EXPECTED_EPOCH_STEPS=11257
export BEVERIN_CHECKPOINT_RING=1 BEVERIN_ROLLBACK=1 BEVERIN_POST_SCAN=1
export BEVERIN_CHECK_ACTIVATIONS=1 BEVERIN_CAPTURE_BAD_BATCH=1 BEVERIN_EMPTY_CACHE_ON_SAVE=1
export BEVERIN_SEGMENT_STEPS=640 BEVERIN_MILESTONE_INTERVAL=4096 CKPT_FREQ=0.0078125
export BEVERIN_BLAS_BACKEND=cublas DSPARK_DTENSOR_ALLGATHER=1 DSPARK_CXI_EAGER=1
export WORKERS=1 PREFETCH=1 NCCL_DEBUG=WARN EXTRACT_MEM=0.62
export EXTRACT_FLAGS='--api-server-count 1 --renderer-num-workers 1'
export EXTRACT_START_ATTEMPTS=1 EXTRACT_HEALTH_SECONDS=7200
export CHAIN=1 TIME=06:00:00 STOP_MARGIN=2400 SBATCH_EXTRA=--no-requeue
bash "$code/methods/dspark/beverin/submit-train.sh" 2>&1 | tee "$DSPARK_SUBMIT_DIR/submit.log"
