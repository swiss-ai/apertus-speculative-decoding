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
mkdir -p "${base}"
exec 9> "${base}/submit.lock"
flock -n 9
if [[ -n "${selection}" ]]; then
    if [[ -f "${base}/selection.json" ]]; then
        cmp "${selection}" "${base}/selection.json"
    else
        cp "${selection}" "${base}/selection.json"
    fi
    selection="${base}/selection.json"
fi
batch_receipt() {
    printf '%s\n' "revision=${revision}" "checkout=${repo}" "stage=${stage}" \
        "partitions=${partitions}" "minutes=${minutes}" "smoke=${smoke}"
    printf '%q ' "$0" "${campaign}" "${stage}" "${attempt}" "${partitions}" "${minutes}" "${selection}"
    printf '\n'
}
if [[ -f "${base}/batch.txt" ]]; then
    batch_receipt | cmp - "${base}/batch.txt"
else
    batch_receipt > "${base}/batch.txt"
fi

record_job() {
    local out="$1" id="$2" receipt
    [[ "${id}" =~ ^[0-9]+(\;[A-Za-z0-9_-]+)?$ ]]
    receipt="$(mktemp "${out}/job-id.XXXXXX")"
    printf '%s\n' "${id}" > "${receipt}"
    mv "${receipt}" "${out}/job-id.txt"
}

job_table() {
    local receipt job_table
    job_table="$(mktemp "${base}/jobs.XXXXXX")"
    for receipt in "${base}"/block-*/job-id.txt; do
        [[ -f "${receipt}" ]] || continue
        printf '%s\t%s\n' "$(<"${receipt}")" "${receipt%/job-id.txt}" >> "${job_table}"
    done
    mv "${job_table}" "${base}/jobs.tsv"
}

admission_rejection() {
    grep -Eq 'QOS(MaxSubmitJobPer(User|Account)|GrpSubmitJobs)Limit|AssocMaxSubmitJobLimit' "$1"
}

submit_one() {
    local out="$1" response id
    shift
    if [[ ! -f "${out}/job-id.txt" ]]; then
        for response in "${out}"/submit-attempt-*.stdout; do
            [[ -f "${response}" ]] || continue
            id="$(<"${response}")"
            if [[ "${id}" =~ ^[0-9]+(\;[A-Za-z0-9_-]+)?$ ]]; then
                record_job "${out}" "${id}"
                break
            fi
        done
    fi
    if [[ ! -f "${out}/job-id.txt" ]]; then
        for response in "${out}"/submit-attempt-*.stdout; do
            [[ -f "${response}" ]] || continue
            if ! admission_rejection "${response%.stdout}.stderr"; then
                echo "inspect the ambiguous prior submission before retrying: ${response}" >&2
                return 1
            fi
        done
    fi
    while [[ ! -f "${out}/job-id.txt" ]]; do
        response="$(mktemp "${out}/submit-attempt-XXXXXX.stdout")"
        if sbatch "$@" > "${response}" 2> "${response%.stdout}.stderr"; then
            record_job "${out}" "$(<"${response}")"
        else
            cat "${response%.stdout}.stderr" >&2
            # Retry explicit admission-limit rejections. An unclear transport error
            # can mean Slurm already received the job, so preserve it for inspection.
            admission_rejection "${response%.stdout}.stderr" || return 1
            sleep 30
        fi
    done
    job_table
    printf '%s\t%s\n' "$(<"${out}/job-id.txt")" "${out}"
}

for block in "${blocks[@]}"; do
    for ((p = 1; p <= partitions; p++)); do
        out="${base}/block-${block}-part-${p}"
        mkdir -p "${out}"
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
        submit_one "${out}" "${opts[@]}"
    done
done
