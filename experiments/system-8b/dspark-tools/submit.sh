#!/usr/bin/env bash
# Run from the pinned sparse checkout after inspecting the queue.
set -euo pipefail
umask 077
root=${1:?absolute campaign directory}
attempt=${2:?new attempt name}
stage=${3:?stage}
part=${4:?partition}
minutes=${5:?wall time in minutes}
shift 5
repo=$(git rev-parse --show-toplevel)
rev=$(git rev-parse HEAD)
here="$repo/experiments/system-8b/dspark-tools"
[[ $root = /* && $attempt =~ ^[[:alnum:]_-]+$ && $minutes =~ ^[0-9]+$ ]]
[[ $part =~ ^(debug|normal|preemptable|normal,preemptable)$ ]]
[[ -z $(git status --porcelain --untracked-files=no) ]]
case "$stage" in
    smoke) [[ $# == 0 ]] ;;
    screen|confirm|official)
        [[ $# == 2 && $1 =~ ^[1-8](,[1-8])*$ && $2 =~ ^[[:alnum:]_-]+$ ]]
        if [[ $stage == confirm ]]; then [[ $1 =~ ^[1-8]$ ]]; fi
        python3 - "$stage" "$root/$2" <<'CHECK'
import json
import sys
from pathlib import Path

stage, source = sys.argv[1], Path(sys.argv[2])
if stage == "screen":
    for variant in ("current", "reference"):
        if not json.loads((source / variant / "smoke.json").read_text())["passed"]:
            raise SystemExit("smoke failed")
else:
    record = json.loads((source / "selection.json").read_text())
    if not record["selected"] or not record["projection"]:
        raise SystemExit("requires frozen selection and estimate")
CHECK
        ;;
    *) exit 2 ;;
esac
python3 "$here/runtime.py" "$root"
out="$root/$attempt"
mkdir "$out"
if [[ $stage == official || $stage == confirm ]]; then
    cp "$root/$2/selection.json" "$out/"
fi
squeue -h -u "$USER" -o '%i|%j|%T|%r|%Q|%P' > "$out/queue.txt"
# Do not queue ahead of active or eligible work, including other campaigns.
if awk -F'|' '$2 !~ /^tu8-/ && $4 !~ /^(Dependency|DependencyNeverSatisfied|JobHeldUser)$/ {print; busy=1}
             END {exit !busy}' "$out/queue.txt"; then
    echo 'Deferring for research jobs' >&2
    exit 3
fi
args=(--parsable --account=d_research_serving --nice=10000 --partition="$part"
      --time="$minutes" --job-name="tu8-$attempt" --output="$out/job.out"
      "$here/run.sbatch" "$repo" "$rev" "$root" "$out" "$stage" "$@")
printf '%q ' sbatch "${args[@]}" > "$out/submit-command.txt"
printf '\n' >> "$out/submit-command.txt"
sbatch "${args[@]}" | tee "$out/job-id.txt"
