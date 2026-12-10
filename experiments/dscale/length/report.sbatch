#!/usr/bin/env bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=14G --time=01:00:00 --job-name=dscale-length-report --no-requeue
# Submit each freeze or evaluation separately. Confirmation requires a completed freeze.
set -euo pipefail
umask 027
root=${1:?protected run root}
action=${2:?use freeze or evaluate}
split=${3:?archive or confirmation}
traces=${4:?development input for freeze, evaluation split for evaluate}
selection=${5:?fit root for freeze, freeze.json for evaluate}
manifest=${6:-}
out=$root/runs/$SLURM_JOB_ID
mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
cp SOURCE_REVISION SOURCE_ARCHIVE.sha256 SOURCE_FILES.sha256 "$out/"
sha256sum -c SOURCE_FILES.sha256
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
scontrol write batch_script "$SLURM_JOB_ID" "$out/batch-script.sh"
source experiments/dscale/length/xfer-runtime.sh
case "$action" in
    freeze) script=experiments/dscale/freeze_budgets.py ;;
    evaluate) script=experiments/dscale/length_report.py ;;
    *) exit 2 ;;
esac
args=("$python_bin" "$script" "$split" "$traces" "$selection" "$out/$action")
if [[ -n $manifest ]]; then args+=(--manifest "$manifest"); fi
printf '%q ' "${args[@]}" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
"${args[@]}"
(cd "$out" && find "$action" -type f -print0 | sort -z | xargs -0 sha256sum > artifacts.sha256)
