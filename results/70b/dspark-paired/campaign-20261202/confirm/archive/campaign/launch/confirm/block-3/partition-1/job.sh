#!/usr/bin/env bash
#SBATCH --job-name=pair70b-confirm
#SBATCH --account=infra01
#SBATCH --partition=normal
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=/iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b/results-20261202-paired/launch/confirm/block-3/partition-1/job.out
set -euo pipefail
umask 077
echo "job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST} started=$(date -u +%FT%TZ)" > "/iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b/results-20261202-paired/launch/confirm/block-3/partition-1/slurm.txt"
srun --overlap --nodes=1 --ntasks=1 nvidia-smi \
  --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw,clocks.sm \
  --format=csv,noheader,nounits -lms 1000 > "/iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b/results-20261202-paired/launch/confirm/block-3/partition-1/gpu.csv" 2> "/iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b/results-20261202-paired/launch/confirm/block-3/partition-1/gpu.err" &
SAMPLER=$!
trap 'kill "$SAMPLER" 2>/dev/null || true' EXIT
CACHE="/iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b/results-20261202-paired/cache/${SLURM_JOB_ID}"
mkdir -p "$CACHE"
srun --overlap --nodes=1 --ntasks=1 --cpus-per-task=64 --environment="/iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b/results-20261202-paired/environment.toml" \
  env PYTHONNOUSERSITE=1 SWEEP_CACHE_ROOT="$CACHE/vllm" TRITON_CACHE_DIR="$CACHE/triton" \
  FLASHINFER_WORKSPACE_BASE="$CACHE/flashinfer" XDG_CACHE_HOME="$CACHE/xdg" \
  CUDA_CACHE_PATH="$CACHE/cuda" bash -c \
  'export PYTHONPATH="/iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b/code-58a2be4ea/src:${PYTHONPATH:-}"; exec python3 "/iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b/code-58a2be4ea/experiments/system-70b/dspark-paired/run-paired.py" "confirm" --campaign /iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b/results-20261202-paired --block 3 --partition 1 --partitions 1 --selection /iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b/results-20261202-paired/selection.json --output /iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b/results-20261202-paired/confirm/block-3/partition-1 '
