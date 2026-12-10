#!/usr/bin/env bash
# One MI300 GPU per model/workload, generation and capture in separate processes.
set -euo pipefail
umask 027
root=$1
source=$2
prior=${3:-}
out=$root/runs/$SLURM_JOB_ID
mkdir "$out"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
srun --ntasks=1 --gpus-per-task=4 --network=disable_rdzv_get \
    --environment="$source/experiments/dscale/beverin.toml" \
    bash -c 'cd -- "$1" && exec bash experiments/dscale/length/run_fresh.sh "$2" "$3"' _ "$source" "$root" "$prior"
