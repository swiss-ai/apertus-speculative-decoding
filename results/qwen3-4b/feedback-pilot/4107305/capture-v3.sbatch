#!/bin/bash
#SBATCH --job-name=qwen-feedback-trace
#SBATCH --account=d_research_serving
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --chdir=/iopsstor/scratch/cscs/faruk_zahiragic/scheduler-feedback-dec04/source-641a66293c1feaefec5224f8207c8aa7a8db3b52-v2
#SBATCH --environment=/iopsstor/scratch/cscs/faruk_zahiragic/scheduler-feedback-dec04/source-641a66293c1feaefec5224f8207c8aa7a8db3b52-v2/environment.toml
#SBATCH --output=/iopsstor/scratch/cscs/faruk_zahiragic/scheduler-feedback-dec04/%j.out
set -euo pipefail
export TRITON_CACHE_DIR=/tmp/feedback-cache/triton TORCHINDUCTOR_CACHE_DIR=/tmp/feedback-cache/inductor XDG_CACHE_HOME=/tmp/feedback-cache/xdg FLASHINFER_WORKSPACE_BASE=/tmp/feedback-cache/flashinfer VLLM_CONFIG_ROOT=/tmp/feedback-cache/vllm-config CUDA_CACHE_PATH=/tmp/feedback-cache/cuda VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
test "$(cat SOURCE_REVISION)" = "641a66293c1feaefec5224f8207c8aa7a8db3b52"
bash experiments/qwen-feedback/capture.sh "/iopsstor/scratch/cscs/faruk_zahiragic/scheduler-feedback-dec04/capture-$SLURM_JOB_ID"
