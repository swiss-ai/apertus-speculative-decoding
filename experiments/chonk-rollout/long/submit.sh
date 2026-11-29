#!/bin/bash
set -euo pipefail
edf=${1:?EDF path on Clariden}
block=${2:?smoke, serial, round-6-r0, round-6-r1, round-0-r0, round-2-r0 or round-4-r0}
dependency=${3:?stage job ID for smoke, smoke job ID for full rounds}
retry_job=${4:-}
script=$(dirname "$(realpath "$0")")
cd "$script/../../.."
CHONK_PAIR=long CHONK_LONG_BLOCK="$block" exec bash "$script/../masked/submit.sh" \
    "$edf" "$dependency" "$retry_job"
