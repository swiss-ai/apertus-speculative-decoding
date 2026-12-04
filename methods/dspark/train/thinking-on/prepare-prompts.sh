#!/usr/bin/env bash
# Run on a compute node. DATA contains the restricted, persistent campaign artifacts.
set -euo pipefail
umask 007
: "${DATA:?persistent campaign directory}" "${CODE:?immutable source tree}" "${REVISION:?git commit}"
scripts="${CODE}/methods/dspark/train"
ref=/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-thinking-off/open-perfectblend_prompts_MANIFEST.json
rev=af60f3c18201652a83a93f46fcfee1b646ba3df7
parts=256
mkdir -p "${DATA}/source"
exec 9>"${DATA}/source/prepare.lock"
flock 9
cd "${DATA}/source"
if [[ -f prompts/READY ]]; then
    (cd prompts && sha256sum -c --quiet SHA256SUMS)
    exit 0
fi
mkdir -p "${rev}"
cd "${rev}"
while read -r digest name; do
    if ! echo "${digest}  ${name}" | sha256sum --status -c; then
        curl --fail --location --retry 4 --connect-timeout 20 --output "${name}.partial" \
            "https://huggingface.co/datasets/mlabonne/open-perfectblend/resolve/${rev}/data/${name}"
        echo "${digest}  ${name}.partial" | sha256sum -c
        mv "${name}.partial" "${name}"
    fi
done < "${scripts}/thinking-on/opb.sha256"
stage="$(mktemp -d "${DATA}/source/build.XXXXXX")"
/users/faruk_zahiragic/miniconda/bin/python "${scripts}/make_opb_shards.py" \
    --opb-dir "${PWD}" --out "${stage}" --shards 4 --parts "${parts}" --manifest "${ref}"
cd "${stage}"
total="$(cat parts/part-*.jsonl | wc -l)"
[[ "${total}" -eq 1358781 && "$(ls parts/part-*.jsonl | wc -l)" -eq "${parts}" ]]
cp "${ref}" reference-manifest.json
sha256sum MANIFEST.json reference-manifest.json parts/part-*.jsonl opb_shuffled_seed0_shard*.jsonl > SHA256SUMS
printf '%s\n' "git=${REVISION}" "dataset_revision=${rev}" "parts=${parts}" "prompts=${total}" "job=${SLURM_JOB_ID:-}" > READY
mv -T "${stage}" "${DATA}/source/prompts"
