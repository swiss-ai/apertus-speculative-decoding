#!/bin/bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=2 --time=00:30:00
#SBATCH --job-name=chonk-long-reduce
set -euo pipefail
umask 077
tools=${1:?directory containing the pinned reducer}
out=${2:?new protected output directory}
smoke=${3:?completed smoke allocation directory}
shift 3
runtime=/iopsstor/scratch/cscs/$USER/chonk-v02-claim-scores/runtime-494c2be7/runtime.tgz
runtime_hash=6eed27ff7086906626c81aa7cf374c1ff1198808f5ddb9d05b358067033ea4a7

mkdir "$out"
printf '%s  %s\n' "$runtime_hash" "$runtime" | sha256sum -c > "$out/runtime-verified.txt"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
tar xzf "$runtime" -C "$tmp"
py="$tmp/cpython-3.13.15-linux-x86_64-gnu/bin/python3.13"
printf '%q ' "$0" "$tools" "$out" "$smoke" "$@" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
receipts=(command.txt reduce.log runtime-verified.txt slurm.txt summary.json)
if [[ $# == 1 && $1 == --smoke-only ]]; then
    "$py" "$tools/reduce_matrix.py" --smoke "$smoke" --smoke-only "$out/summary.json" \
        > "$out/reduce.log" 2>&1
else
    serial=${1:?completed serial allocation directory}
    grades=${2:?protected scoring output directory}
    shift 2
    (cd "$grades" && sha256sum -c SHA256REPORT) > "$out/grades-verified.txt"
    "$py" "$tools/reduce_matrix.py" --smoke "$smoke" --serial-run "$serial" \
        --grades "$grades/counts.json" "$@" "$out/summary.json" > "$out/reduce.log" 2>&1
    "$py" "$tools/report_matrix.py" "$out/summary.json" "$out/report.md"
    receipts+=(grades-verified.txt report.md)
fi
(
    cd "$out"
    sha256sum "${receipts[@]}" > SHA256SUMS
    sha256sum -c --status SHA256SUMS
    sha256sum SHA256SUMS
)
