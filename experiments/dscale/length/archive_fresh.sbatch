#!/usr/bin/env bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=8G --time=00:20:00 --job-name=dscale-length-archive
# Copy a completed capture and verify the bytes of both split bundles.
set -euo pipefail
umask 027
scratch=$1
archive=$2
capture_job=$3
recovery_manifest=${4:-}
original=$scratch/runs/$capture_job
destination=$archive/runs/$capture_job
if [[ -n $recovery_manifest ]]; then
    test -s "$recovery_manifest"
    (cd "$original" && sha256sum --strict --quiet -c "$recovery_manifest")
else
    for split in development confirmation; do
        test -s "$original/$split/COMPLETE"
        test -s "$original/$split/artifacts.sha256"
    done
fi
test -s "$original/accounting.psv"
mkdir "$destination"
cp -a "$original/." "$destination/"
for suffix in launch out submission; do
    cp -p "$scratch/runs/$capture_job.$suffix" "$destination/"
done
if [[ -n $recovery_manifest ]]; then
    cp -p "$recovery_manifest" "$destination/recovery-inputs.sha256"
    (cd "$destination" && sha256sum --strict --quiet -c recovery-inputs.sha256)
else
    for split in development confirmation; do
        (cd "$destination/$split" && sha256sum --strict --quiet -c artifacts.sha256)
    done
fi
cd "$destination"
scontrol show job "$SLURM_JOB_ID" > archive-slurm.txt
find . -type f -print0 | sort -z | xargs -0 sha256sum > "$scratch/runs/archive-$SLURM_JOB_ID.sha256"
cp -p "$scratch/runs/archive-$SLURM_JOB_ID.sha256" archive-files.sha256
sha256sum --strict --quiet -c archive-files.sha256
sha256sum archive-files.sha256
