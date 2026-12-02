#!/usr/bin/env bash
set -euo pipefail
umask 077

campaign="${1:?absolute campaign directory}"
stage="${2:?screen or confirm}"
attempt="${3:?new batch name}"
partitions="${4:?partition count per logical block}"
minutes="${5:?allocation minutes per job}"
selection="${6:-}"
repo="$(git rev-parse --show-toplevel)"
revision="$(git -C "${repo}" rev-parse HEAD)"
entry="${repo}/experiments/system-8b/dspark-paired"

case "${stage}" in
    screen) blocks=(1 2) ;;
    confirm) blocks=(1 2 3 4 5) ;;
    *) echo 'stage must be screen or confirm' >&2; exit 2 ;;
esac
if [[ "${campaign}" != /* || ! "${attempt}" =~ ^[A-Za-z0-9_-]+$ ||
      ! "${partitions}" =~ ^[1-9][0-9]*$ || ! "${minutes}" =~ ^[1-9][0-9]*$ ]] ||
   (( minutes > 720 )); then
    echo 'invalid campaign, batch name, partition count, or allocation duration' >&2
    exit 2
fi
if [[ "${stage}" == confirm && ! -f "${selection}" ]]; then
    echo 'confirmation requires the frozen screen selection' >&2
    exit 2
fi
if [[ "${stage}" == screen && -n "${selection}" ]]; then
    echo 'screen does not accept a selection' >&2
    exit 2
fi
if [[ -n "$(git -C "${repo}" status --porcelain --untracked-files=no)" ]]; then
    echo 'expected a clean pinned campaign checkout' >&2
    exit 2
fi
smoke="${PAIR8B_SMOKE_DIR:-${campaign}/smoke}"
python3 - "${smoke}/smoke.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    receipt = json.load(stream)
if receipt.get("passed") is not True:
    raise SystemExit("native-template smoke has not passed")
PY
cmp "${campaign}/runtime.json" "${entry}/runtime.json"
corpus="${campaign}/corpus"
if [[ ! -f "${corpus}/corpus-manifest.json" ]]; then
    echo "missing frozen corpus at ${corpus}" >&2
    exit 2
fi
base="${campaign}/${stage}/${attempt}"
mkdir -p "${campaign}/${stage}"
mkdir "${base}"
if [[ -n "${selection}" ]]; then
    cp "${selection}" "${base}/selection.json"
    selection="${base}/selection.json"
fi
printf '%s\n' "revision=${revision}" "checkout=${repo}" "stage=${stage}" \
    "partitions=${partitions}" "minutes=${minutes}" "smoke=${smoke}" > "${base}/batch.txt"
printf '%q ' "$0" "$@" >> "${base}/batch.txt"
printf '\n' >> "${base}/batch.txt"
for block in "${blocks[@]}"; do
    for ((p = 1; p <= partitions; p++)); do
        out="${base}/block-${block}-part-${p}"
        mkdir "${out}"
        args=("${stage}" --block "${block}" --partition "${p}" --partitions "${partitions}" --corpus "${corpus}")
        if [[ -n "${selection}" ]]; then
            args+=(--selection "${selection}")
        fi
        opts=(--parsable --account=d_research_serving --partition=normal --time="${minutes}"
              --job-name="paired8b-${stage}-b${block}p${p}" --output="${out}/job.out"
              "${entry}/run.sbatch" "${repo}" "${revision}" "${campaign}" "${out}" "${args[@]}")
        {
            printf 'sbatch '
            printf '%q ' "${opts[@]}"
            printf '\n'
        } > "${out}/submit-command.txt"
        id="$(sbatch "${opts[@]}")"
        printf '%s\n' "${id}" > "${out}/job-id.txt"
        printf '%s\t%s\n' "${id}" "${out}" | tee -a "${base}/jobs.tsv"
    done
done
