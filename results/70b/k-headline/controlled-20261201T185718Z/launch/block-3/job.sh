#!/bin/bash
#SBATCH --job-name=kgrid70b-b3
#SBATCH --account=d_research_serving
#SBATCH --partition=normal
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/code-d0541178/results/70b/k-headline/controlled-20261201T185718Z/launch/block-3/job.out
set -euo pipefail
echo "job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST} started=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/code-d0541178/results/70b/k-headline/controlled-20261201T185718Z/launch/block-3/slurm.txt"
srun --overlap --nodes=1 --ntasks=1 nvidia-smi \
  --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw,clocks.sm \
  --format=csv,noheader,nounits -lms 1000 > "/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/code-d0541178/results/70b/k-headline/controlled-20261201T185718Z/launch/block-3/gpu.csv" 2> /dev/null &
SAMPLER=$!
CACHE="/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/cache/controlled-20261201T185718Z/block-3-${SLURM_JOB_ID}"
mkdir -p "${CACHE}"
if [ "0" = "1" ]; then
  # Image, target and drafter hashes before any timing (reused by later campaigns).
  srun --overlap --nodes=1 --ntasks=1 --cpus-per-task=64 --environment="/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/code-d0541178/results/70b/k-headline/controlled-20261201T185718Z/environment.toml" \
    env PYTHONNOUSERSITE=1 python3 "/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/code-d0541178/experiments/system-70b/dspark-kgrid/run-block.py" preflight --output "/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/code-d0541178/results/70b/k-headline/controlled-20261201T185718Z/preflight.json" \
    || status=$?
fi
# Extend the image's PYTHONPATH (it carries /workspace/vllm), never replace it.
if [ -z "${status:-}" ]; then
  srun --overlap --nodes=1 --ntasks=1 --cpus-per-task=64 --environment="/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/code-d0541178/results/70b/k-headline/controlled-20261201T185718Z/environment.toml" \
    env PYTHONNOUSERSITE=1 KGRID_BRANCH="eval/dspark-70b-kgrid-clariden-20261201" KGRID_REVISION="d0541178443253526ba5c1b117c24f19cd4f5f06" \
    SWEEP_CACHE_ROOT="${CACHE}/vllm" TRITON_CACHE_DIR="${CACHE}/triton" \
    FLASHINFER_WORKSPACE_BASE="${CACHE}/flashinfer" XDG_CACHE_HOME="${CACHE}/xdg" \
    CUDA_CACHE_PATH="${CACHE}/cuda" bash -c \
    'export PYTHONPATH="/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/code-d0541178/src:${PYTHONPATH:-}"; exec python3 "/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/code-d0541178/experiments/system-70b/dspark-kgrid/run-block.py" block --campaign "/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/code-d0541178/results/70b/k-headline/controlled-20261201T185718Z" --block 3' \
    || status=$?
fi
kill ${SAMPLER} 2> /dev/null || true
exit ${status:-0}
