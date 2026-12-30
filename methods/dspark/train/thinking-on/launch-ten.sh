#!/usr/bin/env bash
# One allocation on the 112570-update thinking-on schedule.
# check|start [previous_job saved_step stop_step scan_sha256 [validation_job [pending_script_sha256]]]
# check-return|start-return use the scanned recovery tree for this and later allocations.
# check-quota|start-quota previous_job saved_step stop_step scan_sha256 validation_job [pending_script_sha256]
# check|start after-ok previous_job script_sha256 [last_validation_sha256]
# check|start validate-final interrupted_job verified_finite_sha256
# The stop is absolute. Use 0 in the final epoch to let validation finish naturally.
set -euo pipefail
umask 007
mode="${1:?check or start}"
[[ "$mode" =~ ^(check|start)(-quota|-return)?$ ]] || exit 2
[[ $# == 1 || $# == 5 || ( $# == 4 && ( "$2" == validate-final || "$2" == after-ok ) ) ||
   ( ( $# == 6 || $# == 7 ) && "$2" =~ ^[1-9][0-9]*$ && "$6" =~ ^[1-9][0-9]*$ ) ]] || exit 2
code="$(cd "$(dirname "$0")/../../../.." && pwd)"
scripts="$code/methods/dspark/train/thinking-on"
scratch="/iopsstor/scratch/cscs/$USER/apertus-70b-thinking-dec04"
campaign=/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04
study="$campaign/ten-epoch-dec22"
plan="$code/experiments/train-70b/dspark-thinking-on-10ep-20261219"
export WORK="$study/training" RUN_ID=opb70b-on-10ep-dec22
if [[ "$mode" == *-return ]]; then
  [[ $# -ge 4 ]]
  export WORK="$study/clariden-recovery-4346115-08569c9035ca7242db0f4975b7b74e8d503bd721/training"
elif [[ -e "$study/clariden-claim-4346115" ]]; then
  echo "The original Beverin tree was superseded by the verified recovery" >&2
  exit 1
fi
export SPECULATORS="$scratch/trainer-7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00"
export SIDE_DEPS="$scratch/trainer-deps" DATA="$campaign/matched/on-only"
export TARGET_MODEL=/capstor/store/cscs/swissai/infra01/hf_models/models/swiss-ai/Apertus-v1.5-70B
export DSPARK_TRAIN_PACKS="$DATA/training-packs.npz"
export DSPARK_TEN_EPOCH=1
unset DSPARK_TEN_PREVIOUS DSPARK_TEN_FROM DSPARK_TEN_SCAN DSPARK_TEN_FINAL_MARKER DSPARK_TEN_PARENT_SCRIPT
unset DSPARK_TEN_LAST_VALIDATION DSPARK_TEN_REFUSED DSPARK_TEN_PENDING_SCRIPT
rev="$(cat "$code/REVISION")"
[[ "$rev" =~ ^[a-f0-9]{40}$ && "$code" == "$scratch/src/$rev" ]]
[[ "$(cat "$code/BRANCH")" == experiment/70b-thinking-ten-epoch-dec19 ]]
[[ "$USER" == faruk_zahiragic && "$(hostname -s)" == beverin-* ]]
exec 9<"$campaign/control/beverin.lock"
flock -n 9
[[ ! -e "$study/heads" ]]
[[ -s "$TARGET_MODEL/config.json" && -d "$SPECULATORS/.git" && -d "$SIDE_DEPS" ]]
queue="$(squeue --me --noheader --format='%i|%j|%T')"
active="$(awk 'tolower($0) ~ /(dspark.*70b|opb70b).*([0-9]+ep|ten|on-only)/' <<< "$queue")"
# Only reopen the exact December 29 client-side rejection. These hashes bind
# the command, invocation, and quota error with empty stdout and no job ID.
cancelled=0
if [[ "$mode" == *-quota ]]; then
  [[ $# == 6 || $# == 7 ]]
  rejected="$study/after-826445-retry-828188"
  (cd "$rejected" && sha256sum --quiet -c - <<'RECEIPTS'
12c1ec929a0e47d12c6263b5c828c657b22f5d17109a2fec0001cc49233aa1e4  submit.cmd
53319e4819da9bf784583a7d68d6e6f698c96960fbeb4dc0cd6d023536afc1e6  sbatch-argv.json
c387cac487bbe9fd8a55d55db70ab97da31b14e2fe7705c3548f9d486195930f  sbatch-result.json
RECEIPTS
  )
  read -r _ _ _ previous saved end scan refused pin < "$rejected/submit.cmd"
  [[ "$2 $3 $4 $5 $6 ${7-$pin}" == "$previous $saved $end $scan $refused $pin" ]]
  # Include jobs that have already left the queue since the predecessor ended.
  recent="$(sacct -u "$USER" -nPX -S 2026-12-29T19:10:00 --name="dspark-70b-$RUN_ID" \
    -o JobID,State%60,AllocNodes,ElapsedRaw)"
  if [[ "$recent" == "$refused|PENDING|0|0" ]]; then
    [[ $# == 7 ]]
  elif [[ "$recent" =~ ^828188\|CANCELLED(\ by\ [0-9]+)?\|0\|0$ ]]; then
    [[ $# == 7 && -z "$active" && ! -e "$WORK/logs/dspark-70b-$RUN_ID-$refused.out" ]]
    cancelled=1
  else
    [[ $# == 6 && "$recent" =~ ^828188\|FAILED\|[0-9]+\|[0-9]+$ ]]
  fi
fi
if [[ "$mode" == *-quota || "$mode" == *-return ]]; then
  lfs quota -p 8954 /capstor/scratch/cscs | awk '
    NF >= 8 && $(NF-3) ~ /^[0-9]+$/ && $(NF-2) ~ /^[0-9]+$/ {
      count++
      ok = $(NF-3) + 0 < $(NF-2) + 0
    }
    END { if (count != 1 || !ok) { print "Capstor scratch file quota unavailable or exceeded"; exit 1 } }
  '
fi
if [[ "${2:-}" == after-ok ]]; then
  [[ "$3" =~ ^[1-9][0-9]*$ && "$4" =~ ^[a-f0-9]{64}$ ]]
  if [[ $# == 5 ]]; then
    [[ "$5" =~ ^[a-f0-9]{64}$ ]]
    export DSPARK_TEN_LAST_VALIDATION="$5"
  fi
  [[ "$active" == "$3|dspark-70b-$RUN_ID|PENDING" || "$active" == "$3|dspark-70b-$RUN_ID|RUNNING" ]]
elif [[ "$cancelled" == 1 ]]; then
  export DSPARK_TEN_PENDING_SCRIPT="$7"
elif [[ $# == 7 ]]; then
  [[ "$active" == "$6|dspark-70b-$RUN_ID|PENDING" && "$7" =~ ^[a-f0-9]{64}$ ]]
  pin="$(scontrol write batch_script "$6" - | sha256sum | cut -d' ' -f1)"
  [[ "$pin" == "$7" ]]
  export DSPARK_TEN_PENDING_SCRIPT="$pin"
elif [[ -n "$active" ]]; then
  echo 'Another 70B thinking-on allocation is active' >&2
  exit 1
fi
history="$(sacct -u "$USER" -nPX -S 2026-12-21 -o JobID,JobName%100,State,ExitCode)"
if [[ $# == 1 ]]; then
  [[ ! -e "$WORK/runs/$RUN_ID" ]]
  if grep -Fq "dspark-70b-$RUN_ID" <<< "$history"; then
    echo 'A previous submission already exists' >&2
    exit 1
  fi
  export DSPARK_TEN_PILOT=1 DSPARK_SUBMIT_DIR="$study/submission"
  export DATA_PROVENANCE="$WORK/data-provenance" DSPARK_SUBMIT_TAG="on-ten-${rev:0:20}"
  stop=640
  wall=06:00:00
elif [[ "$2" == after-ok ]]; then
  export DSPARK_TEN_PILOT=0 DSPARK_TEN_PREVIOUS="$3" DSPARK_TEN_PARENT_SCRIPT="$4"
  export DSPARK_SUBMIT_DIR="$study/after-$3" DSPARK_SUBMIT_TAG="on-ten-$3-${rev:0:12}"
  export DATA_PROVENANCE="$DSPARK_SUBMIT_DIR/data-provenance"
elif [[ "$2" == validate-final ]]; then
  [[ $# == 4 && "$3" =~ ^[1-9][0-9]*$ && "$4" =~ ^[a-f0-9]{64}$ ]]
  grep -Eq "^${3}[|]dspark-70b-${RUN_ID}[|](TIMEOUT|PREEMPTED|NODE_FAIL)[|]" <<< "$history"
  export DSPARK_TEN_PILOT=0 DSPARK_TEN_PREVIOUS="$3" DSPARK_TEN_FINAL_MARKER="$4"
  export DSPARK_SUBMIT_DIR="$study/validate-$3" DSPARK_SUBMIT_TAG="on-ten-val-$3-${rev:0:12}"
  export DATA_PROVENANCE="$DSPARK_SUBMIT_DIR/data-provenance"
  stop=0
  wall=10:00:00
else
  [[ "$2" =~ ^[1-9][0-9]*$ && "$3" =~ ^[1-9][0-9]*$ && "$4" =~ ^(0|[1-9][0-9]*)$ && "$5" =~ ^[a-f0-9]{64}$ ]]
  if [[ "$2" == 4346115 ]]; then
    [[ "$mode" == *-return && $# == 5 && "$3" == 21993 && "$4" == 25400 ]]
    recent="$(sacct -u "$USER" -nPX -S 2026-12-29T19:10:00 --name="dspark-70b-$RUN_ID" \
      -o JobID,State%60,AllocNodes,ElapsedRaw)"
    [[ "$recent" == '828188|FAILED|16|19' ]]
    grep -Fxq "828188|dspark-70b-$RUN_ID|FAILED|1:0" <<< "$history"
    failed_log="$study/training/logs/dspark-70b-$RUN_ID-828188.out"
    echo "05eff00f5ae46bf7673dffaf7bd805f013c96555d0d235f7ceec223929a1be3a  $failed_log" | sha256sum --quiet -c -
    [[ ! -e "$study/training/runs/$RUN_ID/deployments/828188" ]]
  else
    grep -Fxq "$2|dspark-70b-$RUN_ID|COMPLETED|0:0" <<< "$history"
  fi
  export DSPARK_TEN_PILOT=0 DSPARK_TEN_PREVIOUS="$2" DSPARK_TEN_FROM="$3" DSPARK_TEN_SCAN="$5"
  export DSPARK_SUBMIT_DIR="$study/after-$2" DSPARK_SUBMIT_TAG="on-ten-$2-${rev:0:12}"
  if [[ $# -ge 6 ]]; then
    if [[ $# == 6 ]]; then
      grep -Fxq "$6|dspark-70b-$RUN_ID|FAILED|1:0" <<< "$history"
    fi
    export DSPARK_TEN_REFUSED="$6"
    export DSPARK_SUBMIT_DIR="$study/after-$2-retry-$6" DSPARK_SUBMIT_TAG="on-ten-retry-$6-${rev:0:12}"
    if [[ "$mode" == *-quota ]]; then
      export DSPARK_SUBMIT_DIR="$DSPARK_SUBMIT_DIR-after-quota"
    fi
  fi
  export DATA_PROVENANCE="$DSPARK_SUBMIT_DIR/data-provenance"
  stop="$4"
  wall=24:00:00
  if [[ "$2" == 4346115 ]]; then wall=22:15:00; fi
fi
[[ ! -e "$DSPARK_SUBMIT_DIR" ]]
export PYTHONDONTWRITEBYTECODE=1
DSPARK_TEN_PAYLOAD="$(sha256sum "$code/PAYLOAD.sha256" | cut -d' ' -f1)"
export DSPARK_TEN_PAYLOAD
python3 "$scripts/ten_preflight.py" source
if [[ -n "${DSPARK_TEN_PARENT_SCRIPT:-}" ]]; then
  bounds="$(scontrol write batch_script "$DSPARK_TEN_PREVIOUS" - | python3 "$scripts/ten_dependency.py" forecast)"
  read -r stop wall <<< "$bounds"
  echo "AFTER_OK $DSPARK_TEN_PREVIOUS stop=$stop wall=$wall"
elif [[ -n "${DSPARK_TEN_FINAL_MARKER:-}" ]]; then
  python3 "$scripts/ten_preflight.py" validate-final
elif [[ "$DSPARK_TEN_PILOT" == 0 ]]; then
  BEVERIN_SEGMENT_STEPS="$stop" python3 "$scripts/ten_preflight.py" resume
fi
if [[ "$mode" == check* ]]; then echo "READY $RUN_ID $rev"; exit 0; fi
# mkdir and the scheduler-bin receipt are both one-shot, including after SSH disconnects.
mkdir "$DSPARK_SUBMIT_DIR"
DSPARK_REAL_SBATCH="$(command -v sbatch)"
export DSPARK_REAL_SBATCH
[[ "$DSPARK_REAL_SBATCH" == /usr/bin/sbatch ]]
export PATH="$scripts/scheduler-bin:$PATH"
mkdir -p "$DATA_PROVENANCE"
cp "$DATA/../comparison.json" "$DATA/dataset-manifest.json" "$plan/schedule.json" \
   "$code/BRANCH" "$code/REVISION" "$code/PAYLOAD.sha256" "$DATA_PROVENANCE/"
{ printf 'bash %q' "$scripts/launch-ten.sh"; printf ' %q' "$@"; printf '\n'; } > "$DSPARK_SUBMIT_DIR/submit.cmd"
# Eliminate inherited debug, validation, scheduler, and retry overrides before sbatch.
for key in $(compgen -e); do
    case "$key" in
        BEVERIN_*|SBATCH_*|SLURM_*|DSPARK_FAULT_*|MAX_STEPS|MAX_ATTEMPTS|CHECK_ROWS|GRAD_CKPT|DEPENDENCY|\
        TRAIN_GPUS|EXTRACT_GPUS|EXTRACT_EAGER|EDF|EXTRA_PYTHONPATH|PYTHONPATH|STALL_MINUTES)
            unset "$key" ;;
    esac
done
export NODES=16 SEQ=8192 ANCHORS=512 EPOCHS=10 LR=3e-4 LAYERS='1 20 39 58 77'
export TRAIN_DATA_RATIO=0.8336774347316372
export BEVERIN_ALPS=1 BEVERIN_SINGLE_EPOCH=0 BEVERIN_EXPECTED_EPOCH_STEPS=11257
export BEVERIN_CHECKPOINT_RING=1 BEVERIN_ROLLBACK=1 BEVERIN_POST_SCAN=1
if [[ -n "${DSPARK_TEN_FINAL_MARKER:-}" || "${DSPARK_TEN_PREVIOUS:-}" == 4346115 ]]; then
  export BEVERIN_ROLLBACK=0 MAX_ATTEMPTS=1
fi
export BEVERIN_CHECK_ACTIVATIONS=1 BEVERIN_CAPTURE_BAD_BATCH=1 BEVERIN_EMPTY_CACHE_ON_SAVE=1
export BEVERIN_SEGMENT_STEPS="$stop" BEVERIN_MILESTONE_INTERVAL=4096 CKPT_FREQ=0.0078125
export BEVERIN_BLAS_BACKEND=cublas DSPARK_DTENSOR_ALLGATHER=1 DSPARK_CXI_EAGER=1
export WORKERS=1 PREFETCH=1 NCCL_DEBUG=WARN EXTRACT_MEM=0.62
export EXTRACT_FLAGS='--api-server-count 1 --renderer-num-workers 1'
export EXTRACT_START_ATTEMPTS=1 EXTRACT_HEALTH_SECONDS=7200
export CHAIN=1 TIME="$wall" STOP_MARGIN=2400 SBATCH_EXTRA=--no-requeue
if [[ -n "${DSPARK_TEN_PARENT_SCRIPT:-}" ]]; then
  export DEPENDENCY="afterok:$DSPARK_TEN_PREVIOUS"
elif [[ -n "${DSPARK_TEN_PENDING_SCRIPT:-}" && "$cancelled" == 0 ]]; then
  export DEPENDENCY="afterany:$DSPARK_TEN_REFUSED"
fi
bash "$code/methods/dspark/beverin/submit-train.sh" 2>&1 | tee "$DSPARK_SUBMIT_DIR/submit.log"
