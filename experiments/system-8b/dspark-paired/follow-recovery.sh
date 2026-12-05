#!/usr/bin/env bash
set -euo pipefail
umask 077

campaign="${1:?campaign directory}"
previous="${2:?original controller directory}"
control="${3:?new recovery controller directory}"
repo="$(git rev-parse --show-toplevel)"
entry="${repo}/experiments/system-8b/dspark-paired"
original_batch="${campaign}/screen/initial/batch.txt"
benchmark_repo="$(sed -n 's/^checkout=//p' "${original_batch}")"
revision="$(sed -n 's/^revision=//p' "${original_batch}")"
export PAIR8B_SMOKE_DIR="$(sed -n 's/^smoke=//p' "${original_batch}")"
export PYTHONPATH="${benchmark_repo}/src"

test "$(git -C "${benchmark_repo}" rev-parse HEAD)" = "${revision}"
test -z "$(git -C "${benchmark_repo}" status --porcelain --untracked-files=no)"
mkdir "${control}"
trap 'printf "%s\n" "$?" > "${control}/exit-code.txt"' EXIT
printf '%s\n' "$(git -C "${repo}" rev-parse HEAD)" > "${control}/recovery-revision.txt"
printf '%s\n' "${revision}" > "${control}/benchmark-revision.txt"

# The original controller must finish writing its terminal-state and checksum receipts.
while [[ ! -s "${previous}/exit-code.txt" || ! -s "${previous}/gpu-hours.json" ]]; do
    sleep 30
done
if [[ "$(<"${previous}/exit-code.txt")" == 0 || -e "${campaign}/confirm/initial" ]]; then
    echo 'the original controller has already continued to confirmation' >&2
    exit 1
fi

python3 "${entry}/recover.py" "${campaign}" screen watch "${control}/screen"
selection="${control}/selection.json"
projection="${control}/projection.json"
python3 -m apertus_bench.dspark_paired select --size 8b --root "${control}/screen" --out "${selection}"
python3 -m apertus_bench.dspark_paired project --size 8b --root "${control}/screen" \
    --selection "${selection}" --out "${projection}"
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
cd "${benchmark_repo}"
experiments/system-8b/dspark-paired/submit-blocks.sh \
    "${campaign}" confirm initial "${partitions}" "${minutes}" "${selection}"
python3 "${entry}/recover.py" "${campaign}" confirm watch "${control}/confirm"
python3 -m apertus_bench.dspark_paired report --size 8b --root "${control}/confirm" \
    --selection "${selection}" --out "${control}/report.json"
archive="${campaign}-shareable"
python3 "${entry}/archive.py" --raw "${campaign}" --out "${archive}"
(cd "${archive}" && sha256sum --check --quiet SHAREABLE-SHA256SUMS)
python3 - "${control}/report.json" <<'PY'
import json
import sys
from pathlib import Path

if json.loads(Path(sys.argv[1]).read_text())["complete"] is not True:
    raise SystemExit("confirmation report lists incomplete or rejected comparisons")
PY
printf '%s\n' "${archive}" > "${campaign}/shareable-archive.txt"
