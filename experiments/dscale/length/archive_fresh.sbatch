#!/usr/bin/env bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=8G --time=00:20:00 --job-name=dscale-length-archive
# Copy a completed capture and verify the bytes of both split bundles.
set -euo pipefail
umask 027
scratch=$1
archive=$2
capture_job=$3
original=$scratch/runs/$capture_job
destination=$archive/runs/$capture_job
for split in development confirmation; do
    test -s "$original/$split/COMPLETE"
    test -s "$original/$split/artifacts.sha256"
done
test -s "$original/accounting.psv"
mkdir "$destination"
cp -a "$original/." "$destination/"
for suffix in launch out submission; do
    cp -p "$scratch/runs/$capture_job.$suffix" "$destination/"
done
for split in development confirmation; do
    (cd "$destination/$split" && sha256sum --strict --quiet -c artifacts.sha256)
done
cd "$destination"
scontrol show job "$SLURM_JOB_ID" > archive-slurm.txt
find . -type f -print0 | sort -z | xargs -0 sha256sum > "$scratch/runs/archive-$SLURM_JOB_ID.sha256"
cp -p "$scratch/runs/archive-$SLURM_JOB_ID.sha256" archive-files.sha256
sha256sum --strict --quiet -c archive-files.sha256
sha256sum archive-files.sha256
