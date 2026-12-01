#!/usr/bin/env bash
# Prepare the native Apertus registry and model mounts for the nightly comparison.
set -euo pipefail

base_image="${1:?pinned nightly squashfs}"
wrapper="${2:?snapshot of the PR 22 aperture model module}"
out="${3:?new overlay directory}"
variant="${4:-loader-patch}"
recipe_dir="$(cd "$(dirname "$0")" && pwd)"
pkg=usr/local/lib/python3.14/dist-packages
wrapper_sha=b50309a3b390f1358898c12f22f1bb28c055f470a2cb78652fee345dee5c233a
printf '%s  %s\n' "${wrapper_sha}" "${wrapper}" | sha256sum -c - >&2
mkdir "${out}"

case "${variant}" in
    model-pr) dirs=(vllm/model_executor/models) ;;
    loader-patch) dirs=(vllm/config vllm/model_executor/models vllm/v1/worker/gpu/spec_decode/dspark) ;;
    *) echo "expected model-pr or loader-patch" >&2; exit 2 ;;
esac
paths=("${dirs[@]/#/${pkg}/}")
if [[ -d "${base_image}" ]]; then
    for path in "${paths[@]}"; do
        mkdir -p "${out}/$(dirname "${path}")"
        cp -a "${base_image}/${path}" "${out}/${path}"
    done
else
    unsquashfs -q -d "${out}" "${base_image}" "${paths[@]}" >&2
fi
base="${out}/${pkg}"

install -m 0644 "${wrapper}" "${base}/vllm/model_executor/models/apertus_mm.py"
python3 - "${base}/vllm/model_executor/models/registry.py" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
anchor = '    "AudioFlamingo3ForConditionalGeneration": ('
entry = (
    '    "Apertus1p5ForConditionalGeneration": (\n'
    '        "apertus_mm",\n'
    '        "Apertus1p5ForConditionalGeneration",\n'
    '    ),\n'
)
if source.count(anchor) != 1 or "Apertus1p5ForConditionalGeneration" in source:
    raise SystemExit("unexpected base model registry")
path.write_text(source.replace(anchor, entry + anchor, 1))
PY

if [[ "${variant}" == loader-patch ]]; then
    git -C "${base}" apply --check "${recipe_dir}/vllm-apertus-dspark-loader.patch"
    git -C "${base}" apply "${recipe_dir}/vllm-apertus-dspark-loader.patch"
fi
for path in "${paths[@]}"; do
    printf '%s/%s:/%s:ro\n' "${out}" "${path}" "${path}"
done
