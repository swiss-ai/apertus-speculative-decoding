#!/usr/bin/env bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=12G --time=00:30:00 --job-name=dscale-length-fit --no-requeue

set -euo pipefail
umask 027
root=${1:?run root required}
archive=${2:?archived capture run required}
development=${3:-}
out=$root/runs/$SLURM_JOB_ID

mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
date -u
hostname
cp SOURCE_REVISION SOURCE_ARCHIVE.sha256 "$out/"
sha256sum -c SOURCE_FILES.sha256
cp SOURCE_FILES.sha256 "$out/"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
scontrol write batch_script "$SLURM_JOB_ID" "$out/batch-script.sh"
lscpu > "$out/cpu.txt"
old_scratch=/iopsstor/scratch/cscs/faruk_zahiragic/dscale-reproduction-dec04
runtime=/iopsstor/scratch/cscs/faruk_zahiragic/chonk-v02-claim-scores/runtime-494c2be7/runtime.tgz
printf '%s  %s\n' 6eed27ff7086906626c81aa7cf374c1ff1198808f5ddb9d05b358067033ea4a7 "$runtime" \
    ec831939765474162efb6c8c813e2b10908b26b04eaf98ac3e2972fa12d189b9 "$old_scratch/uv-x86" \
    | tee "$out/runtime.sha256" | sha256sum -c -
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
tar xzf "$runtime" -C "$tmp"
python_bin="$tmp/cpython-3.13.15-linux-x86_64-gnu/bin/python3.13"
export UV_CACHE_DIR="$old_scratch/uv-cache-x86"
export PYTHONPATH="$tmp/libs"
wheel='https://download-r2.pytorch.org/whl/cpu/torch-2.11.0%2Bcpu-cp313-cp313-manylinux_2_28_x86_64.whl#sha256=45025d7752dbc6b4c784c03afaee9c5f19730ce084b2e43fc9a2fe1677d9ff86'
"$old_scratch/uv-x86" pip install --offline --python "$python_bin" --target "$tmp/libs" \
    --only-binary=:all: "$wheel" numpy==2.3.5
"$old_scratch/uv-x86" pip freeze --python "$python_bin" --path "$tmp/libs" > "$out/packages.txt"
"$python_bin" -c 'import sys, numpy, torch; print(sys.version, numpy.__version__, torch.__version__); print(torch.__config__.show())' > "$out/runtime.txt"
sha256sum "$python_bin" "$archive/archive-files.sha256" > "$out/runtime-inputs.sha256"
pids=()
for model in 4b 8b; do
    args=("$python_bin" experiments/dscale/fit_study.py --archive-model "$archive/$model")
    if [[ -n $development ]]; then
        args+=(--development-model "$development/$model")
    fi
    args+=(--output "$out/$model")
    printf '%q ' "${args[@]}" > "$out/$model.command"
    printf '\n' >> "$out/$model.command"
    "${args[@]}" > "$out/$model.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 ))
(
    cd "$out"
    find 4b 8b -type f -print0 | sort -z | xargs -0 sha256sum > artifacts.sha256
)
date -u
