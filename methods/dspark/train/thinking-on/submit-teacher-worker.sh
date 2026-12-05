#!/usr/bin/env bash
# An empty slot waits for the cross-cluster controller to grant one source shard.
set -euo pipefail
umask 007
: "${CAMPAIGN:?}" "${MIGRATION_PLAN:?}" "${SLOT:?}" "${WORKER_NAME:?}"
SOURCE_TREE="$(cd "$(dirname "$0")/../../../.." && pwd)"
export SOURCE_TREE CAMPAIGN MIGRATION_PLAN SLOT
dep=()
[[ -z "${PILOT_DEPENDENCY:-}" ]] || dep=("--dependency=afterok:${PILOT_DEPENDENCY}" --kill-on-invalid-dep=yes)
sbatch "${dep[@]}" --parsable -A infra01 -p mi300 -N1 -n1 -c32 --gpus-per-node=4 --exclusive --no-requeue \
       -t 12:00:00 --job-name="$WORKER_NAME" --output="${CAMPAIGN}/provenance/teacher-worker-%j.out" \
       --wrap 'umask 007; exec python3 "$SOURCE_TREE/methods/dspark/train/thinking-on/teacher_lease.py" worker "$CAMPAIGN" "$MIGRATION_PLAN" "$SLOT"'
