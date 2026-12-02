#!/usr/bin/env bash
set -euo pipefail
umask 077

campaign="${1:?campaign directory}"
smoke_job="${2:?native smoke job ID}"
control="${3:?new controller directory}"
repo="$(git rev-parse --show-toplevel)"
entry="${repo}/experiments/system-8b/dspark-paired"
export PYTHONPATH="${repo}/src"
export PAIR8B_SMOKE_DIR="${PAIR8B_SMOKE_DIR:-${campaign}/smoke}"

mkdir "${control}"
printf '%s\n' "$(git -C "${repo}" rev-parse HEAD)" > "${control}/revision.txt"
printf '%s\n' "${smoke_job}" > "${control}/smoke-job-id.txt"

wait_jobs() {
    local stage="$1" ids="$2" data job state exit_code active succeeded
    local -a expected
    IFS=, read -r -a expected <<< "${ids}"
    while true; do
        active=0
        succeeded=0
        if data="$(sacct -X -n -P -j "${ids}" --format=JobIDRaw,State,ExitCode)"; then
            while IFS='|' read -r job state exit_code; do
                [[ -n "${job}" ]] || continue
                case "${state%% *}:${exit_code}" in
                    COMPLETED:0:0) succeeded=$((succeeded + 1)) ;;
                    PENDING:*|RUNNING:*|CONFIGURING:*|COMPLETING:*|SUSPENDED:*|REQUEUED:*)
                        active=$((active + 1)) ;;
                esac
            done <<< "${data}"
            if (( $(wc -l <<< "${data}") >= ${#expected[@]} && active == 0 )) &&
               [[ -n "${data}" ]]; then
                break
            fi
        fi
        sleep 30
    done
    printf '%s\n' "${data}" > "${control}/${stage}-states.tsv"
    sacct -X -P -j "${ids}" \
        --format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,NodeList,Account,Partition,Start,End \
        > "${control}/${stage}-accounting.tsv"
    (( succeeded == ${#expected[@]} ))
}

action() {
    python3 -m apertus_bench.dspark_paired "$@"
}

job_ids() {
    cut -f1 "$1" | cut -d';' -f1 | paste -sd, -
}

archive_checksums() (
    cd "$1"
    find . -type d -name cache -prune -o -type f ! -name SHA256SUMS -print0 |
        LC_ALL=C sort -z | xargs -0 -r sha256sum > SHA256SUMS
)

wait_archive() {
    local code=0
    wait_jobs "$1" "$2" || code=$?
    archive_checksums "$3"
    return "${code}"
}

record_usage() {
    local status="$?"
    printf '%s\n' "${status}" > "${control}/exit-code.txt"
    python3 - "${control}" <<'PY'
import csv
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
usage = []
for path in sorted(root.glob('*-accounting.tsv')):
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter='|'):
            gpu = re.search(r'\bgres/gpu=(\d+)(?:,|$)', row['AllocTRES'])
            gpu_hours = int(gpu[1]) * int(row['ElapsedRaw']) / 3600 if gpu else 0
            usage.append({'stage': path.stem.removesuffix('-accounting'), 'job_id': row['JobIDRaw'],
                          'node': row['NodeList'], 'state': row['State'], 'gpu_hours': gpu_hours})
with (root / 'gpu-hours.json').open('x') as stream:
    json.dump({'jobs': usage, 'allocated_gpu_hours': sum(job['gpu_hours'] for job in usage)},
              stream, indent=2)
    stream.write('\n')
PY
}
trap record_usage EXIT

wait_archive smoke "${smoke_job}" "${PAIR8B_SMOKE_DIR}"
"${entry}/submit-blocks.sh" "${campaign}" screen initial 1 360
screen="${campaign}/screen/initial"
wait_archive screen "$(job_ids "${screen}/jobs.tsv")" "${screen}"
selection="${control}/selection.json"
projection="${control}/projection.json"
action select --size 8b --root "${screen}" --out "${selection}"
action project --size 8b --root "${screen}" --selection "${selection}" --out "${projection}"
read -r partitions minutes < <(python3 - "${projection}" <<'PY'
import json
import math
import sys
with open(sys.argv[1]) as stream:
    projection = json.load(stream)
partitions = projection['recommended_partitions']
if partitions is None:
    raise SystemExit('no confirmation partition count fits the projected walltime')
peak_hours = projection['options'][str(partitions)]['max_hours']
print(partitions, min(720, max(60, math.ceil(peak_hours * 60) + 60)))
PY
)
"${entry}/submit-blocks.sh" "${campaign}" confirm initial "${partitions}" "${minutes}" "${selection}"
confirm="${campaign}/confirm/initial"
wait_archive confirm "$(job_ids "${confirm}/jobs.tsv")" "${confirm}"
action report --size 8b --root "${confirm}" --selection "${selection}" --out "${control}/report.json"
