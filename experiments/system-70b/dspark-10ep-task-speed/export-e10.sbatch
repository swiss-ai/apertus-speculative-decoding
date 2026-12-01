#!/bin/bash
# Export the final (epoch 10) 70B DSpark drafter of the 16-node Beverin run as a
# servable head on the shared /iopsstor scratch, with the run's provenance.
#   sbatch -A d_research_serving -p xfer experiments/system-70b/dspark-10ep-task-speed/export-e10.sbatch
# Copying and hashing 13 GB is job work, not login-node work. export-head.sh only
# looks next to the checkpoint for run files, and epochs/epoch-9 is one level
# below checkpoints/, so the run-level files are added afterwards.
#SBATCH --job-name=export-dspark70b-e10
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-task-speed/logs/export-e10-%j.out
set -euo pipefail
# xfer nodes are x86: the login node's PATH (an arm64 conda python3) comes along
# with sbatch's exported environment and cannot run there.
export PATH="/usr/bin:/bin:${PATH}"
REPO="${EXPORT_REPO:-/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-task-speed/code}"
RUN=/iopsstor/scratch/cscs/faruk_zahiragic/beverin-feasibility/runs/opb-thinkoff-16n-alps-10epoch-20261107T134658Z
DEST=/iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark70b/heads/dspark-70b-opb-thinkoff-16n-alps-10epoch-e10
FINAL_LINK=767699  # the job that trained the last step (81,795); 768426 ran the last validation

echo "job=${SLURM_JOB_ID} node=$(hostname) revision=$(git -C "${REPO}" rev-parse HEAD)"
bash "${REPO}/methods/dspark/train/export-head.sh" "${RUN}/checkpoints/epochs/epoch-9" "${DEST}"
chmod u+w "${DEST}"
mkdir "${DEST}/run-provenance"
for f in run.yaml train_command.txt speculators.patch rollback-ledger.json; do
  cp "${RUN}/checkpoints/${f}" "${DEST}/run-provenance/"
done
for job in "${FINAL_LINK}" 768426; do
  mkdir "${DEST}/run-provenance/deployment-${job}"
  for f in repo-revision.txt speculators-revision.txt speculators.patch container.sha256 image-oci.txt \
           slurm-job.txt launch.sbatch environment.toml; do
    if [ -f "${RUN}/deployments/${job}/${f}" ]; then
      cp "${RUN}/deployments/${job}/${f}" "${DEST}/run-provenance/deployment-${job}/"
    fi
  done
done
printf '%s\n' "run=${RUN}" "checkpoint=${RUN}/checkpoints/epochs/epoch-9" "global_step=81795" \
  "export_job=${SLURM_JOB_ID}" "export_revision=$(git -C "${REPO}" rev-parse HEAD)" \
  > "${DEST}/run-provenance/source.txt"
chmod -R a-w "${DEST}"
ls -la "${DEST}" "${DEST}/run-provenance"
cat "${DEST}/checkpoint_sha256.txt"
