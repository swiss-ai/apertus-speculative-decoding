#!/usr/bin/env bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=8G --time=00:20:00 --job-name=dscale-length-reproduce
set -euo pipefail
umask 027
source=$1
out=$2/$SLURM_JOB_ID
mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
cd "$source"
cp SOURCE_REVISION "$out/"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
old_scratch=/iopsstor/scratch/cscs/faruk_zahiragic/dscale-reproduction-dec04
runtime=/iopsstor/scratch/cscs/faruk_zahiragic/chonk-v02-claim-scores/runtime-494c2be7/runtime.tgz
printf '%s  %s\n' 6eed27ff7086906626c81aa7cf374c1ff1198808f5ddb9d05b358067033ea4a7 "$runtime" \
    ec831939765474162efb6c8c813e2b10908b26b04eaf98ac3e2972fa12d189b9 "$old_scratch/uv-x86" \
    | tee "$out/runtime.sha256" | sha256sum -c -
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
tar xzf "$runtime" -C "$tmp"
py="$tmp/cpython-3.13.15-linux-x86_64-gnu/bin/python3.13"
export UV_CACHE_DIR="$old_scratch/uv-cache-x86"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$tmp/libs:$PWD/experiments/dscale"
wheel='https://download-r2.pytorch.org/whl/cpu/torch-2.11.0%2Bcpu-cp313-cp313-manylinux_2_28_x86_64.whl#sha256=45025d7752dbc6b4c784c03afaee9c5f19730ce084b2e43fc9a2fe1677d9ff86'
"$old_scratch/uv-x86" pip install --offline --python "$py" --target "$tmp/libs" \
    --only-binary=:all: "$wheel" numpy==2.3.5
"$old_scratch/uv-x86" pip freeze --python "$py" --path "$tmp/libs" > "$out/packages.txt"
"$py" experiments/dscale/length/reproduce.py results/dscale/beverin-797744 "$out/reproduced.json"
(cd "$out" && sha256sum reproduced.json > artifacts.sha256)
