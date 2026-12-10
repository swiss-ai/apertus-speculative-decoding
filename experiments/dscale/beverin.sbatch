#!/usr/bin/env bash
# Run one independent DScale replay on four MI250X GCDs inside one allocation.
set -euo pipefail
umask 027
root=${1:?shared DScale input and output root}
source=${2:?verified source extraction}
export DSCALE_ROCM=1
srun --network=disable_rdzv_get --environment="$source/experiments/dscale/beverin.toml" \
    --chdir="$source" bash experiments/dscale/run.sh "$root"
