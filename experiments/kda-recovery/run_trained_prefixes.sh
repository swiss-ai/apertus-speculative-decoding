#!/usr/bin/env bash
#SBATCH --job-name=chonk-kda-prefixes
#SBATCH --account=d_research_serving
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:12:00
set -euo pipefail
umask 077
: "${KDA_BRANCH:?}" "${KDA_SOURCE:?}"
code=$PWD/experiments/kda-recovery
run=$PWD/run-$SLURM_JOB_ID
mkdir "$run"
cp "$code"/{environment.toml,check_trained_prefixes.py,run_trained_prefixes.sh} "$run/"
cd "$run"
checkpoint=/capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/chonk/posttraining/chonk-lc-16k-v0.2-iter_0018315
printf '%s\n' "$KDA_BRANCH" "$KDA_SOURCE" "$checkpoint" > source.txt
scontrol show job "$SLURM_JOB_ID" > slurm.txt
nvidia-smi -q > gpu.txt
sha256sum environment.toml check_trained_prefixes.py run_trained_prefixes.sh > sources.sha256
image=$(awk -F'"' '/^image = / {print $2}' environment.toml)
sha256sum "$image" > image.sha256 &
hash_pid=$!
export TRITON_CACHE_DIR=/tmp/chonk-kda-prefixes-$SLURM_JOB_ID
options=()
[[ ${KDA_RAGGED:-0} != 1 ]] || options+=(--ragged)
printf '%q ' python "$PWD/check_trained_prefixes.py" "$checkpoint" "$PWD/check.json" "${options[@]}" > command.txt
srun -n1 --cpu-bind=none --environment="$PWD/environment.toml" \
     python "$PWD/check_trained_prefixes.py" "$checkpoint" "$PWD/check.json" "${options[@]}"
wait "$hash_pid"
