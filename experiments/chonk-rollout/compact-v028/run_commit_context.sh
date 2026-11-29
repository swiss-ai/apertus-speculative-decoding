#!/bin/bash
set -eu
dir=${1:?isolated evidence directory}
runtime=${2:?absolute runtime overlay directory}
target=${3:?staged target}
export PYTHONPATH="$runtime" VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
export FLASHINFER_WORKSPACE_BASE="$dir/cache" HF_HOME="$dir/cache/hf"
export XDG_CACHE_HOME="$dir/cache" TORCH_HOME="$dir/cache/torch" TRITON_CACHE_DIR="$dir/cache/triton"
mkdir -p "$dir/cache/.cache/flashinfer"
exec python3 "$dir/check_commit_context.py" "$target"
