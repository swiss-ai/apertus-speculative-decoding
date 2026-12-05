#!/usr/bin/env bash
# Run on a Beverin login host from the immutable analysis checkout.
set -euo pipefail
umask 007
campaign=${1:?protected campaign directory}
pilot_revision=${2:?Beverin generation revision}
job=${3:?Beverin pilot job ID}
[[ "$job" =~ ^[0-9]+$ && "$pilot_revision" =~ ^[a-f0-9]{40}$ ]]
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=/usr/bin/python3.11
target="$campaign/teacher-handoff/pilots/$job"
mkdir -p "$target"
exec 9>"$target/postflight.lock"
flock -n 9 || exit 0

# Read the allocation record, excluding the component steps and old job IDs.
while true; do
    accounting=$(sacct -X -nP -j "$job" -o JobIDRaw,State,ExitCode || true)
    status=$(awk -F '|' -v job="$job" '$1 == job {print $2, $3}' <<< "$accounting")
    case "$status" in
        "COMPLETED 0:0") break ;;
        ""|PENDING*|CONFIGURING*|RUNNING*|COMPLETING*|SUSPENDED*|REQUEUED*|RESIZING*)
            sleep 60 ;;
        *) echo "Beverin job $job ended with accounting '$status'. Pilot remains incomplete." >&2; exit 1 ;;
    esac
done
clariden="$campaign/pilots/49a461c01ab7172c79401c38b423c763c77554fe"
beverin="$campaign/pilots-beverin/$pilot_revision"
part="$campaign/source/prompts/parts/part-000.jsonl"
export PYTHONPATH="$here" PYTHONDONTWRITEBYTECODE=1
"$python" "$here/../../beverin/teacher-certify.py" "$part" "$beverin" \
    --job "$job" --reference-runtime "$clariden/launch-4107741/runtime-sha256.txt"
"$python" "$here/compare_pilots.py" "$clariden" "$beverin" "$part" "$target/paired-platform.json"
sha256sum "$target/paired-platform.json"
