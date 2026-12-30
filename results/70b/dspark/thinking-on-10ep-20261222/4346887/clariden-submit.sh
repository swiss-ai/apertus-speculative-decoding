#!/usr/bin/env bash
# Check or submit exactly one verified Clariden continuation.
set -euo pipefail
umask 077
if [[ $# != 8 || ( "$1" != check && "$1" != start ) ]]; then
    echo "Usage: $0 check|start PREVIOUS STEP STOP SCAN_SHA256 FINISH_SHA256 PARTITION HOURS" >&2
    exit 2
fi
mode=$1
export DSPARK_TEN_PREVIOUS="$2" DSPARK_TEN_FROM="$3" CONTINUE_STOP="$4"
export DSPARK_TEN_SCAN="$5" PREVIOUS_PROOF="$6"
[[ "$2" =~ ^[1-9][0-9]+$ && "$3" =~ ^[1-9][0-9]*$ && "$4" =~ ^(0|[1-9][0-9]*)$ ]]
[[ "$5" =~ ^[0-9a-f]{64}$ && "$6" =~ ^[0-9a-f]{64}$ ]]
[[ "$7" == normal || "$7" == preemptable ]]
[[ "$8" =~ ^[1-9][0-9]?$ ]]
if [[ "$7" == normal ]]; then (( $8 <= 12 )); else (( $8 <= 24 )); fi

project=/capstor/store/cscs/swissai/infra01
root="$project/speculative-decoding/dspark-opb-70b-thinking-on-dec04"
study="$root/ten-epoch-dec22"
traincode="/iopsstor/scratch/cscs/$USER/apertus-70b-thinking-dec04"
campaign=$(cd "$(dirname "$0")" && pwd -P)
code=$(cd "$campaign/../../.." && pwd -P)
script="$campaign/clariden-resume.sbatch"
tools="$code/methods/dspark/train/thinking-on"
export TRAIN_REVISION DSPARK_TEN_PAYLOAD
TRAIN_REVISION=$(cat "$code/REVISION")
[[ "$TRAIN_REVISION" =~ ^[a-f0-9]{40}$ && "$code" == "$traincode/src/$TRAIN_REVISION" ]]
[[ "$(cat "$code/BRANCH")" == "experiment/70b-thinking-ten-epoch-dec19" ]]
DSPARK_TEN_PAYLOAD=$(sha256sum "$code/PAYLOAD.sha256" | cut -d' ' -f1)
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export WORK="$study/clariden-recovery-4346115-08569c9035ca7242db0f4975b7b74e8d503bd721/training"
export RUN_ID=opb70b-on-10ep-dec22 DATA="$root/matched/on-only"
export DSPARK_TRAIN_PACKS="$DATA/training-packs.npz"
export SPECULATORS="$traincode/trainer-7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00"
reservation="$study/clariden-claim-$2"
out="$study/clariden-after-$2-$TRAIN_REVISION"
test ! -e "$reservation"
test ! -e "$out"
unset DSPARK_TEN_REFUSED DSPARK_TEN_PENDING_SCRIPT DSPARK_TEN_FINAL_MARKER DSPARK_TEN_PARENT_SCRIPT
test "$(command -v sbatch)" = /usr/bin/sbatch
evidence="$study/provenance/$2-finish"
status=$(sacct -nPX -j "$2" -o JobID,State%30,ExitCode,AllocNodes)
if [[ "$2" == 4346115 ]];then
    evidence="$study/provenance/4346809-recovery"
    test "$status" = "$2|PREEMPTED|0:0|16"
    scan_status=$(sacct -nPX -j 4346809 -o JobID,State%30,ExitCode,AllocNodes)
    test "$scan_status" = "4346809|COMPLETED|0:0|1"
else
    test "$status" = "$2|COMPLETED|0:0|16"
fi
(cd "$evidence"
 echo "$6  manifest.sha256" | sha256sum --quiet -c -
 sha256sum --quiet -c manifest.sha256
 echo "$5  finiteness-scan.json" | sha256sum --quiet -c -
 cmp finiteness-scan.json "$WORK/runs/$RUN_ID/deployments/$2/finiteness-scan.json")
python3 "$tools/ten_preflight.py" source
if [[ "$2" == 4346115 ]];then
    PYTHONPATH="$tools:$code/methods/dspark/beverin" BEVERIN_SEGMENT_STEPS="$4" \
        python3 "$campaign/clariden_resume.py" check-recovery "$WORK/runs/$RUN_ID" "$evidence"
else
    BEVERIN_SEGMENT_STEPS="$4" python3 "$tools/ten_preflight.py" resume
fi
busy=$(squeue --me -h -o '%i|%j|%k' | awk '/opb70b|on-ten-/')
if [[ -n "$busy" ]];then echo "Existing Apertus allocation > $busy" >&2; exit 1; fi
if [[ "$mode" == check ]];then echo "READY $TRAIN_REVISION $7 ${8}h"; exit 0;fi

# A new revision cannot claim the same predecessor while it is in use.
mkdir "$reservation"
mkdir "$out"
printf '%s\n' "$out" > "$reservation/submission.txt"
cd "$out"
cp "$script" requested.sbatch
date -u +%FT%TZ > requested-at.txt
{ printf 'bash %q' "$0";printf ' %q' "$@";printf '\n'; } > submit.cmd
for key in $(compgen -e); do
    case "$key" in
        BEVERIN_*|SBATCH_*|SLURM_*|DSPARK_FAULT_*|MAX_STEPS|MAX_ATTEMPTS|CHECK_ROWS|GRAD_CKPT|DEPENDENCY|\
        TRAIN_GPUS|EXTRACT_GPUS|EXTRACT_EAGER|EDF|EXTRA_PYTHONPATH|PYTHONPATH|STALL_MINUTES)
            unset "$key" ;;
    esac
done
export DSPARK_SUBMIT_DIR="$out" DSPARK_SUBMIT_TAG="on-ten-cuda-$2-${TRAIN_REVISION:0:12}"
export DSPARK_REAL_SBATCH=/usr/bin/sbatch
inputs="ALL,TRAIN_REVISION=$TRAIN_REVISION,DSPARK_TEN_PAYLOAD=$DSPARK_TEN_PAYLOAD"
inputs+=",DSPARK_TEN_PREVIOUS=$2,DSPARK_TEN_FROM=$3,CONTINUE_STOP=$4,DSPARK_TEN_SCAN=$5,PREVIOUS_PROOF=$6"
"$tools/scheduler-bin/sbatch" --parsable --no-requeue --partition="$7" --time="$8:00:00" \
    --output="$out/%j.out" --chdir="$out" --export="$inputs" "$script"
