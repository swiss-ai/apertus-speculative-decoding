#!/bin/bash
#SBATCH --account=d_research_serving --partition=debug --nodes=1 --ntasks=1 --cpus-per-task=128
#SBATCH --gpus-per-node=4 --time=01:30:00 --job-name=chonk-prefix-scores --exclude=nid007666 --no-requeue
set -euo pipefail
umask 077
source_bundle=$(realpath "${1:?staged diagnostic bundle}")
serial_job=${2:?completed long serial validation job ID}
[[ "$serial_job" =~ ^[0-9]+$ ]]
root=/iopsstor/scratch/cscs/$USER/chonk-v02-masked
serial=$root/run-$serial_job
[[ $(cat "$serial/long-block.txt") == serial && -s "$serial/complete-time.txt" ]]
run=$root/run-$SLURM_JOB_ID
mkdir "$run" "$run/launch"
cd "$run"
tool=experiments/chonk-rollout/long-v028/forced_prefix
cp "$source_bundle"/{diagnostic-commit.txt,diagnostic-branch.txt,source.tar,source.tar.sha256,source-files.sha256} "$run/"
[[ $(cat diagnostic-commit.txt) =~ ^[0-9a-f]{40}$ ]]
[[ $(cat diagnostic-commit.txt) == "${source_bundle##*/}" ]]
[[ $(cat diagnostic-branch.txt) =~ ^[a-zA-Z0-9_./-]+$ ]]
sha256sum -c source.tar.sha256
tar -xOf source.tar "$tool/run.sbatch" | cmp - "$source_bundle/files/$tool/run.sbatch"
tar -xf source.tar -C "$run/launch"
(cd "$run/launch" && sha256sum -c "$run/source-files.sha256")
cp "$serial/launch/apertus2_overlay.sh" "$run/launch/"
cp "$serial"/{environment.toml,target.sha256,drafter.sha256} "$run/"
cp "$serial/launch.txt" "$run/serial-allocation.txt"
cp "$serial/applied-overlay.sha256" "$run/serial-model-overlay.sha256"
(cd "$serial" && sha256sum -c "$run/serial-model-overlay.sha256") > "$run/serial-model-overlay-check.txt"
sha256sum -c - <<'HASHES'
c83c2aa094c445e1aaaf0c31ccd7291cf5b6065e2dff5316bf00a3da56d7fee8  target.sha256
18cba825daf0e41c39489cda24b472ef8ad3eaad7987773643b7aa30c7a76db9  drafter.sha256
HASHES
image=$(awk -F'"' '/^[[:space:]]*image[[:space:]]*=/ {print $2; exit}' environment.toml)
if [[ "$image" = /* && ! -f "$image" ]]; then
    bash "$run/launch/experiments/chonk-rollout/import-vllm028.sh" \
        "/iopsstor/scratch/cscs/$USER/chonk-v02-images" > image-import.log 2>&1
fi
sha256sum "$image" > image.sha256
[[ $(cut -d' ' -f1 image.sha256) == 088fd67128e36a6635bf2c29b3dbfffdc1f63ca2ee685fdf3b399baa37235e5c ]]
printf 'job=%s\nnode=%s\nserial_job=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$serial_job" > allocation.txt
scontrol show job "$SLURM_JOB_ID" > slurm.txt
nvidia-smi -q > gpus.txt
find launch -type f -print0 | sort -z | xargs -0 sha256sum > launch.sha256
unset SLURM_EXPORT_ENV
tool=$run/launch/$tool
for arm in compact-k3 snapshot-k5 compact-k5 snapshot-k7 compact-k7 plain; do
    echo "Starting forced-prefix checks for $arm"
    srun --export=ALL --kill-on-bad-exit=1 --environment="$run/environment.toml" -n 1 \
        bash "$tool/serve.sh" "$run" "$serial" "$arm"
done
date -u --iso-8601=seconds > complete-time.txt
