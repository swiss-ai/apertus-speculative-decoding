#!/bin/bash
#SBATCH --job-name=opb70b-recover-21993
#SBATCH --account=infra01
#SBATCH --partition=debug
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --no-requeue
# Audit the interrupted run read-only. Only the separate output directory is writable.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 GIT_OPTIONAL_LOCKS=0
project=/capstor/store/cscs/swissai/infra01
root="$project/speculative-decoding/dspark-opb-70b-thinking-on-dec04"
study="$root/ten-epoch-dec22"
base="$study/clariden-trial-21460-783798d12032a40bfc1a10a9e09fd02871b520a6/training"
name=opb70b-on-10ep-dec22
original="$base/runs/$name"
traincode="/iopsstor/scratch/cscs/$USER/apertus-70b-thinking-dec04"
src="$traincode/src/${SCAN_REVISION:?}"
campaign="$src/experiments/train-70b/dspark-thinking-on-10ep-20261219"
scripts="$src/methods/dspark/train/thinking-on"
proof="$study/provenance/4346115-finish"
export SPECULATORS="$traincode/trainer-7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00"
export DATA="$root/matched/on-only"
export DSPARK_TRAIN_PACKS="$DATA/training-packs.npz"
out="${SLURM_SUBMIT_DIR:?}"
[[ "$SCAN_REVISION" =~ ^[0-9a-f]{40}$ && "$out" == "$study/clariden-recovery-4346115-$SCAN_REVISION" ]]
cd "$out"
run="$out/training/runs/$name"
dep="$run/deployments/4346115"
if [[ "${1:-}" == inside ]];then
    export HOME
    HOME=$(mktemp -d /tmp/dspark-recovery-XXXXXXXX)
    export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 DO_NOT_TRACK=1
    export PYTHONPATH="$scripts:$src/methods/dspark/beverin:$src/src"
    export DSPARK_TEN_EPOCH=1
    unset DSPARK_TEN_FROM DSPARK_TEN_PILOT DSPARK_TEN_FINAL_MARKER
    python3 "$campaign/clariden_recover.py" stage "$original" "$run"
    python3 "$src/methods/dspark/beverin/scan_checkpoint.py" --hash \
        --checkpoint "$run/checkpoints/0" --output "$dep/finiteness-scan.json"
    python3 "$campaign/clariden_recover.py" finish "$original" "$run"
    exit 0
fi
[[ "$SLURM_JOB_NUM_NODES" == 1 && "$(cat "$src/REVISION")" == "$SCAN_REVISION" ]]
[[ "$(cat "$src/BRANCH")" == experiment/70b-thinking-ten-epoch-dec19 ]]
test ! -e "$out/training"
mkdir started
scontrol write batch_script "$SLURM_JOB_ID" launch.sbatch
cmp launch.sbatch "$campaign/clariden-recover.sbatch"
cmp requested.sbatch launch.sbatch
printf '%s %s %s\n' "$SLURM_JOB_ID" "$SLURM_JOB_NODELIST" "$(date -u +%FT%TZ)" > started.txt
cp "$src"/{REVISION,BRANCH,PAYLOAD.sha256} .
(cd "$proof"; echo "21ea372391c3e3db1390277fa36dc25665825a82abf7116512c260711b878ed0  manifest.sha256" |sha256sum --quiet -c -
 sha256sum --quiet -c manifest.sha256)
cmp "$original/checkpoints/0/verified-finite.json" "$proof/verified-finite.json"
cmp "$original/checkpoints/0/training_state.json" "$proof/final-training-state.json"
python3 "$scripts/ten_preflight.py" source > source.json
printf '  "%s",\n' "$out" > mounts.txt
for path in "$original" "$src" "$DATA";do
    printf '  "%s:%s:ro",\n' "$path" "$path" >> mounts.txt
done
sed -e 's|{arch}|arm64|g' -e "s|^workdir = .*|workdir = \"$out\"|" \
    -e '/opentela-share/d' -e '/^  "\/users",/d' -e '/^  "\/iopsstor",/d' \
    -e '/^  "\/capstor",/r mounts.txt' -e '/^  "\/capstor",/d' \
    "$src/methods/eagle/configs/train-env.toml" > environment.toml
sha256sum "$project/container-images/ci/vllm_apertus_1.5_release-arm64.sqsh" > container.sha256
cmp "$proof/container.sha256" container.sha256
srun --ntasks=1 --environment="$out/environment.toml" --export=ALL bash "$campaign/clariden-recover.sbatch" inside
(cd "$src";sha256sum --quiet -c PAYLOAD.sha256)
cmp "$original/checkpoints/0/verified-finite.json" "$proof/verified-finite.json"
cp "$run/recovery.json" "$dep"/{finiteness-scan.json,segment-receipts.json} .
cp "$run/checkpoints/0"/{verified-finite.json,training_state.json} .
cmp "$proof/verified-finite.json" verified-finite.json
cmp "$proof/final-training-state.json" training_state.json
date -u +%FT%TZ > finished.txt
