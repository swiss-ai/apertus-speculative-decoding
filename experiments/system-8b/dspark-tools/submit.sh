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
[[ $stage == smoke && -z $(git status --porcelain --untracked-files=no) ]]
python3 "$here/runtime.py" "$root"
out="$root/$attempt"
mkdir "$out"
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
