#!/usr/bin/env bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=16
#SBATCH --mem=40G --time=00:25:00 --job-name=dscale-cpu-check
# Bounded compatibility check for each real target and drafter while GPU capture queues.
set -euo pipefail
root=${1:?dedicated scratch root}
out=$root/runs/$SLURM_JOB_ID
mkdir "$out"
umask 077
exec > >(tee "$out/run.log") 2>&1
cp SOURCE_REVISION "$out/"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
lscpu > "$out/cpu.txt"
runtime=/iopsstor/scratch/cscs/faruk_zahiragic/chonk-v02-claim-scores/runtime-494c2be7/runtime.tgz
printf '%s  %s\n' 6eed27ff7086906626c81aa7cf374c1ff1198808f5ddb9d05b358067033ea4a7 "$runtime" \
    ec831939765474162efb6c8c813e2b10908b26b04eaf98ac3e2972fa12d189b9 "$root/uv-x86" | sha256sum -c -
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
tar xzf "$runtime" -C "$tmp"
py="$tmp/cpython-3.13.15-linux-x86_64-gnu/bin/python3.13"
export UV_CACHE_DIR="$root/uv-cache-x86" HF_HOME="$tmp/hf" XDG_CACHE_HOME="$tmp/cache"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
wheel='https://download-r2.pytorch.org/whl/cpu/torch-2.11.0%2Bcpu-cp313-cp313-manylinux_2_28_x86_64.whl#sha256=45025d7752dbc6b4c784c03afaee9c5f19730ce084b2e43fc9a2fe1677d9ff86'
"$root/uv-x86" pip install --python "$py" --target "$tmp/libs" --only-binary=:all: \
    "$wheel" transformers==4.57.3 huggingface-hub==0.36.0 tokenizers==0.22.1 accelerate==1.12.0 numpy==2.3.5
export PYTHONPATH="$tmp/libs:$PWD/methods/eagle:$PWD/src"
"$root/uv-x86" pip freeze --python "$py" --path "$tmp/libs" > "$out/packages.txt"
for model in 4b 8b; do
    heads=("$root"/models/"${model^^}"-*)
    data=/iopsstor/scratch/cscs/faruk_zahiragic/workload-shape-qwen3-$model
    date -u
    "$py" experiments/dscale/capture.py "$model" "$data/runs/full-20261127" \
        "${heads[0]}" probe-humaneval "$out/$model" --device cpu --smoke
done
date -u
(cd "$out" && sha256sum */trace-*.npz > artifacts.sha256)
