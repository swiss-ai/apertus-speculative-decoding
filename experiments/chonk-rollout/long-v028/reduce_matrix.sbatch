#!/bin/bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=2 --time=00:30:00
#SBATCH --job-name=chonk-long-reduce
set -euo pipefail
umask 077
tools=${1:?directory containing the pinned reducer}
out=${2:?new protected output directory}
smoke=${3:?completed smoke allocation directory}
serial=${4:?completed serial allocation directory}
grades=${5:?protected scoring output directory}
shift 5

mkdir "$out"
(cd "$grades" && sha256sum -c SHA256REPORT) > "$out/grades-verified.txt"
printf '%q ' "$0" "$tools" "$out" "$smoke" "$serial" "$grades" "$@" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
/usr/bin/python3 "$tools/reduce_matrix.py" --smoke "$smoke" --serial-run "$serial" \
    --grades "$grades/counts.json" "$@" "$out/summary.json" > "$out/reduce.log" 2>&1
/usr/bin/python3 "$tools/report_matrix.py" "$out/summary.json" "$out/report.md"
(
    cd "$out"
    sha256sum command.txt grades-verified.txt reduce.log report.md slurm.txt summary.json > SHA256SUMS
    sha256sum -c --status SHA256SUMS
    sha256sum SHA256SUMS
)
