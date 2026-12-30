#!/bin/bash
#SBATCH --job-name=opb70b-on-10ep-cuda-21460
#SBATCH --account=infra01
#SBATCH --partition=preemptable
#SBATCH --time=02:30:00
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --no-requeue
# Run once, in a new work area. A verified Clariden restore is required.
set -euo pipefail
umask 077
for key in $(compgen -e); do
    case "$key" in
        BEVERIN_*|DSPARK_FAULT_*|MAX_STEPS|CHECK_ROWS|GRAD_CKPT|STALL_MINUTES)
            unset "$key" ;;
    esac
done
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 GIT_OPTIONAL_LOCKS=0
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1
project=/capstor/store/cscs/swissai/infra01
root="$project/speculative-decoding/dspark-opb-70b-thinking-on-dec04"
study="$root/ten-epoch-dec22"
traincode="/iopsstor/scratch/cscs/$USER/apertus-70b-thinking-dec04"
export REPO_ROOT="$traincode/src/${TRIAL_REVISION:?}"
export SPECULATORS="$traincode/trainer-7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00"
export SIDE_DEPS="$traincode/trainer-deps"
export TARGET_MODEL="$project/hf_models/models/swiss-ai/Apertus-v1.5-70B"
export DATA="$root/matched/on-only" RUN_ID=opb70b-on-10ep-dec22
export DSPARK_TRAIN_PACKS="$DATA/training-packs.npz"
export ORIGINAL_RUN="$study/training/runs/$RUN_ID"
proof="$study/provenance/4342882-restore"
[[ "$TRIAL_REVISION" =~ ^[0-9a-f]{40}$ ]]
out="$study/clariden-trial-21460-$TRIAL_REVISION"
[[ "$out" == "$SLURM_SUBMIT_DIR" ]]
export WORK="$out/training" DSPARK_DIR="$out/training"
run="$WORK/runs/$RUN_ID"
export BEVERIN_DEPLOYMENT="$run/deployments/$SLURM_JOB_ID"
dep="$BEVERIN_DEPLOYMENT"
tools="$REPO_ROOT/methods/dspark/train/thinking-on"
hooks="$REPO_ROOT/methods/dspark/beverin"
campaign="$REPO_ROOT/experiments/train-70b/dspark-thinking-on-10ep-20261219"
cd "$out"
export NODES=16 SEQ=8192 ANCHORS=512 LR=3e-4 EPOCHS=10 LAYERS="1 20 39 58 77"
export CKPT_FREQ=0.0078125 TRAIN_DATA_RATIO=0.8336774347316372 WORKERS=1 PREFETCH=1
export DSPARK_TEN_EPOCH=1 DSPARK_TEN_PILOT=0 DSPARK_TEN_PREVIOUS=826445
export DSPARK_TEN_FROM=21460 BEVERIN_SEGMENT_STEPS=21524
export DSPARK_TEN_SCAN=852c22566c2d852e389260dc702182406b587e6f9a83c5061b14a94c89723604
export BEVERIN_CHECKPOINT_RING=1 BEVERIN_RING_KEEP=2 BEVERIN_MILESTONE_INTERVAL=4096
export BEVERIN_EXPECTED_EPOCH_STEPS=11257 BEVERIN_SINGLE_EPOCH=0
export BEVERIN_NUMERICAL_GUARD=1 BEVERIN_CHECK_ACTIVATIONS=1 BEVERIN_EMPTY_CACHE_ON_SAVE=1
export BEVERIN_ROLLBACK=0 MAX_ATTEMPTS=1 DSPARK_DTENSOR_ALLGATHER=1 DSPARK_CXI_EAGER=0
export EXTRACT_MEM=0.92 EXTRACT_EAGER=1 EXTRACT_GPUS=0,1 TRAIN_GPUS=2,3
export EXTRACT_START_ATTEMPTS=1 EXTRACT_HEALTH_SECONDS=3600 NCCL_DEBUG=WARN
export PY_PRELUDE="$hooks/apertus15_run.py"
export EXTRACT_FLAGS="--api-server-count 1 --skip-mm-profiling --compilation-config.pass_config.fuse_allreduce_rms false --renderer-num-workers 1 --mm-processor-cache-gb 0"
export BEVERIN_REDUCE_DTYPE=fp32
unset DSPARK_TEN_FINAL_MARKER DSPARK_TEN_PARENT_SCRIPT DSPARK_TEN_REFUSED DSPARK_TEN_PENDING_SCRIPT

if (( $# )); then
    tmp=$(mktemp -d /tmp/dspark-cuda-XXXXXXXX)
    export HOME="$tmp" HF_HOME="$tmp/hf" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export PIP_CACHE_DIR="$tmp/pip" PYTHONUNBUFFERED=1
    export PYTHONPATH="$tools:$hooks${PYTHONPATH:+:$PYTHONPATH}"
    if [[ "$1" == seed ]]; then
        python3 "$campaign/clariden_stage.py"
    elif [[ "$1" == scan ]]; then
        python3 "$hooks/scan_checkpoint.py" --checkpoint "$run/checkpoints/0" \
            --output "$dep/finiteness-scan.json" --hash
    elif [[ "$1" == train ]]; then
        mkdir "$dep/node$SLURM_NODEID"
        hostname > "$dep/node$SLURM_NODEID/hostname.txt"
        nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$dep/node$SLURM_NODEID/gpus.csv"
        env | LC_ALL=C sort | grep -E '^(NCCL_|FI_|OFI_|BEVERIN_|SLURM_JOB_ID=|SLURM_NODEID=|DSPARK_(TEN_|TRAIN_PACKS=|DTENSOR_|CXI_))' \
            > "$dep/node$SLURM_NODEID/resolved-environment.txt"
        if [[ -s "$proof/wheels.sha256" ]]; then
            sha256sum --quiet -c "$proof/wheels.sha256"
            python3 -m pip install -q --no-deps --no-index --target "$tmp/deps" wheels/*.whl
            export PYTHONPATH="$tmp/deps:$PYTHONPATH"
        fi
        python3 -m pip list --disable-pip-version-check --format=json > "$dep/node$SLURM_NODEID/packages.json"
        python3 - <<'PY'
import os
import apertus15_text
from transformers import AutoConfig

def native():
    return type(AutoConfig.from_pretrained(os.environ["TARGET_MODEL"], local_files_only=True))

original = native()
apertus15_text.register_config()
if not original.__module__.startswith("transformers.") or original is not native():
    raise ValueError("the native Swiss AI target configuration changed")
print("CLARIDEN_TARGET", original)
PY
        exec bash "$REPO_ROOT/methods/dspark/train/train-node.sh"
    else
        exit 2
    fi
    exit 0
fi

[[ "$SLURM_JOB_NUM_NODES" == 16 && "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]
export DSPARK_STOP_AT=$(( $(date +%s) + 9000 - 2400 ))
[[ "$(cat "$REPO_ROOT/BRANCH")" == "experiment/70b-thinking-ten-epoch-dec19" ]]
mkdir "$WORK"
echo "fdc3e1d6c2bd2829d31910c002be742c4baada8f86a90c758b8d844b69b9aa96  $TARGET_MODEL/config.json" | sha256sum --quiet -c -
echo "e9082c1054bead8dfc7b7431e6319102e546c29431b0bb6a2a013f82257a5080  $SIDE_DEPS/speculators-0.9.0.dev36.dist-info/METADATA" | sha256sum --quiet -c -
test "$(cat "$REPO_ROOT/REVISION")" = "$TRIAL_REVISION"
scontrol write batch_script "$SLURM_JOB_ID" launch.sbatch
cmp launch.sbatch "$campaign/clariden-trial.sbatch"
printf '%s %s %s\n' "$SLURM_JOB_ID" "$SLURM_JOB_NODELIST" "$(date -u +%FT%TZ)" > started.txt
(cd "$proof"; echo 'a97cd16497f3738c93cf35ff56da2fcf27ebbea915ac6ef8608b216a7f895606  manifest.sha256' | sha256sum --quiet -c -
 sha256sum --quiet -c manifest.sha256)
if [[ -s "$proof/wheels.sha256" ]]; then
    mkdir wheels
    while read -r digest name; do
        [[ "$name" =~ ^wheels/[a-zA-Z0-9_.+-]+\.whl$ && "$digest" =~ ^[a-f0-9]{64}$ ]]
        cp "$study/clariden-restore-21460-$(cat "$proof/REVISION")/$name" "$name"
    done < "$proof/wheels.sha256"
    sha256sum --quiet -c "$proof/wheels.sha256"
fi
python3 "$tools/ten_preflight.py" source > source.json
WORK="$study/training" python3 "$tools/ten_preflight.py" resume | sed "s|^DSPARK_TEN_RESUME_OK ||" > resume.json
image="$project/container-images/ci/vllm_apertus_1.5_release-arm64.sqsh"
sha256sum "$image" > container.sha256
cmp "$proof/container.sha256" container.sha256
cmp "$proof/target.sha256" "$REPO_ROOT/results/70b/dspark/thinking-on-10ep-20261222/826445/finish/checkpoint_sha256.txt"
# Use the same file overlay as the Clariden launcher, confined to this new directory.
patch=serving/patches/vllm-apertus-eagle3-aux-layers.patch
cp "$REPO_ROOT/$patch" vllm.patch
target=workspace/vllm/vllm/model_executor/models/interfaces.py
test ! -e overlay
unsquashfs -q -processors 4 -d overlay "$image" "$target" >/dev/null
echo "f27bb3291aa1fa02850ff21f60313db53adceb5a4932f20ba5d031bb1aa3c0df  overlay/$target" | sha256sum --quiet -c -
patch --batch --forward --fuzz=0 -s -p1 -d overlay < vllm.patch
echo "aa19923fdb16aad1f406f2c75a3d91b41925da9b7f740488db9e7bf1dafe2a70  overlay/$target" > overlay.sha256
sha256sum --quiet -c overlay.sha256
printf '  "%s",\n' "$out" > mounts.txt
for path in "$REPO_ROOT" "$SPECULATORS" "$SIDE_DEPS" "$DATA" "$TARGET_MODEL" "$ORIGINAL_RUN" \
    "$root/matched/comparison.json" "$root/matched/heldout-conversations.txt" "$proof"; do
    printf '  "%s:%s:ro",\n' "$path" "$path" >> mounts.txt
done
printf '  "%s/overlay/%s:/%s:ro",\n' "$out" "$target" "$target" >> mounts.txt
sed -e 's|{arch}|arm64|g' -e "s|^workdir = .*|workdir = \"$out\"|" \
    -e '/opentela-share/d' -e '/^  "\/users",/d' -e '/^  "\/iopsstor",/d' \
    -e '/^  "\/capstor",/r mounts.txt' -e '/^  "\/capstor",/d' \
    "$REPO_ROOT/methods/eagle/configs/train-env.toml" > environment.toml
inside=(--environment="$out/environment.toml" --export=ALL bash "$campaign/clariden-trial.sbatch")
srun --nodes=1 --ntasks=1 "${inside[@]}" seed
mkdir "$dep"
cp launch.sbatch environment.toml container.sha256 source.json resume.json vllm.patch overlay.sha256 "$dep/"
cp "$REPO_ROOT/REVISION" "$dep/repo-revision.txt"
scontrol show job "$SLURM_JOB_ID" > "$dep/slurm-job.txt"
git -C "$SPECULATORS" rev-parse HEAD > "$dep/speculators-revision.txt"
git -C "$SPECULATORS" diff --binary HEAD > "$dep/speculators.patch"
sha256sum "$DATA/state.json" "$DATA/dataset_info.json" > "$dep/dataset-metadata.sha256"
mkdir "$dep/data-provenance"
cp "$REPO_ROOT"/{REVISION,BRANCH,PAYLOAD.sha256} "$campaign/schedule.json" \
    "$root/matched/comparison.json" "$DATA/dataset-manifest.json" "$dep/data-provenance/"
audit=(--work "$WORK" --run-id "$RUN_ID" --job-id "$SLURM_JOB_ID")
python3 "$hooks/audit_train.py" start "${audit[@]}"
export HEAD_NODE
HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
rc=0
srun --nodes=16 --ntasks=16 --ntasks-per-node=1 --kill-on-bad-exit=1 "${inside[@]}" train || rc=$?
if (( rc == 0 )); then
    srun --nodes=1 --ntasks=1 "${inside[@]}" scan || rc=$?
fi
python3 "$hooks/audit_train.py" finish "${audit[@]}" --return-code "$rc" || exit 1
(( rc == 0 ))
python3 - "$dep/segment-receipts.json" <<'PY'
from pathlib import Path
import json
import os
import sys

record = json.loads(Path(sys.argv[1]).read_text())
if (record["job_id"] != os.environ["SLURM_JOB_ID"] or record["initial_step"] != 21460
        or record["global_step"] != 21524 or not record["requested_stop_reached"]
        or record["replayed_rank_updates"] or record["verified_rank_updates"] != 21524 * 32):
    raise ValueError("incomplete 64-update trial")
PY
WORK="$study/training" python3 "$tools/ten_preflight.py" resume --hash | sed "s|^DSPARK_TEN_RESUME_OK ||" > original-after.json
date -u +%FT%TZ > finished.txt
