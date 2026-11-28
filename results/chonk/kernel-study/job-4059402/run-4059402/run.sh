#!/bin/bash
#SBATCH --job-name=kda-recovery
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --account=d_research_serving
#SBATCH --partition=normal
#SBATCH --time=00:45:00
set -euo pipefail
: "${KDA_REVISION:?pass the source git commit}" "${KDA_BRANCH:?pass the task branch}"
code=$PWD/experiments/kda-recovery
run=$PWD/run-$SLURM_JOB_ID
mkdir "$run"
cp "$code"/{environment.toml,run.sh,benchmark_kda.py} "$run/"
cd "$run"
scontrol show job "$SLURM_JOB_ID" > slurm.txt
printf '%s\n' "$KDA_BRANCH" "$KDA_REVISION" > revision.txt
nvidia-smi -q > gpu.txt
sha256sum benchmark_kda.py environment.toml run.sh > sources.sha256
image_path=$(awk -F'"' '/^image = / {print $2}' environment.toml)
sha256sum "$image_path" > image.sha256 &
image_pid=$!
if [[ ${KDA_PROFILE:-0} == 1 ]]; then
    : "${NSYS:?set the path to nsys for device counter collection}"
    srun --overlap -N1 -n1 --cpus-per-task=1 bash "$code/../../serving/gpu-metrics-sampler.sh"         "$PWD/gpu-metrics" 50 60 > sampler.out 2>&1 &
    sampler_pid=$!
fi
set -x
srun --overlap --ntasks=4 --cpu-bind=none --environment="$PWD/environment.toml" --output="$PWD/rank-%t.out" bash -c '
    set -eu
    ks=(3 4 5 7)
    k=${ks[$SLURM_LOCALID]}
    export CUDA_VISIBLE_DEVICES=$(( (SLURM_LOCALID + ${KDA_ROTATE:-0}) % 4 ))
    export TRITON_CACHE_DIR=/tmp/kda-triton-$SLURM_JOB_ID-$k
    options=()
    if [[ ${KDA_PROFILE:-0} == 1 ]]; then options+=(--profile); fi
    exec python "$1/benchmark_kda.py" "$1/k$k.jsonl" --k "$k" "${options[@]}"
' _ "$PWD"
if [[ ${KDA_PROFILE:-0} == 1 ]]; then
    touch gpu-metrics/STOP
    wait "$sampler_pid"
    PYTHONPATH="$code/../../src" python3 -m apertus_bench.gpu_metrics export "$PWD" --nsys "$NSYS"
fi
wait "$image_pid"
