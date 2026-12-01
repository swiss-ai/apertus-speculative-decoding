#!/usr/bin/env bash
# Assemble the upload folders of the 8B drafter release on Clariden scratch and
# verify every file against release/apertus15-8b-drafters/<head>/MANIFEST.json.
# It does NOT upload anything. Run it only after the leads approve the release
# (docs/release/hf-release-checklist.md).
#
#   tools/release/stage-8b-drafters.sh [OUT_DIR]
#
# Run from a checkout of this branch on Clariden. Weights are copied from the
# shared store (DSpark) and fetched read-only from the private pre-upload repo
# (EAGLE: the only complete copy left after the 2026-11-20 scratch purge).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RELEASE_DIR="${REPO_ROOT}/release/apertus15-8b-drafters"
OUT_DIR="${1:-/iopsstor/scratch/cscs/faruk_zahiragic/hf-release-8b-drafters-$(date -u +%Y%m%dT%H%M%SZ)}"
PYTHON="${PYTHON:-${HOME}/miniconda/bin/python}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${OUT_DIR}/.hf-cache}"
export HF_XET_CACHE="${HF_XET_CACHE:-${OUT_DIR}/.hf-cache/xet}"

if [ -e "${OUT_DIR}/dspark-e10-thinking-off" ] || [ -e "${OUT_DIR}/eagle31-e10-thinking-off" ]; then
  echo "refusing to overwrite an existing staging dir: ${OUT_DIR}" >&2
  exit 1
fi
mkdir -p "${OUT_DIR}"

for head in dspark-e10-thinking-off eagle31-e10-thinking-off; do
  "${PYTHON}" "${REPO_ROOT}/tools/release/stage_manifest.py" \
    --manifest "${RELEASE_DIR}/${head}/MANIFEST.json" "${OUT_DIR}/${head}"
done

echo "staged in ${OUT_DIR}; nothing was uploaded"
