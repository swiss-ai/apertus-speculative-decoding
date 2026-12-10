#!/usr/bin/env bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=12G --time=00:30:00 --job-name=dscale-length-fit --no-requeue

set -euo pipefail
umask 027
root=${1:?run root required}
archive=${2:?archived capture run required}
development=${3:-}
out=$root/runs/$SLURM_JOB_ID
python_bin=/users/faruk_zahiragic/miniconda/envs/apertus-1p5-evals/bin/python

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
"$python_bin" -m pip freeze > "$out/packages.txt"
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
