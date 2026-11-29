#!/bin/bash
# Submit the paired diagnostic from a committed checkout. EDF is a path on Clariden.
set -euo pipefail
edf=${1:?remote EDF path}
dependency=${2:?stage job ID, optionally followed by more IDs separated by colons}
retry_job=${3:-}
pair_kind=${CHONK_PAIR:-mask}
case "$pair_kind" in mask|replay|admission|fixed-admitted|depth) ;; *) exit 2 ;; esac
resources=""
if [[ "$pair_kind" == replay ]]; then
    resources="--account=d_research_serving --partition=preemptable --time=01:30:00 --job-name=chonk-kda-replay"
elif [[ "$pair_kind" == admission ]]; then
    resources="--account=d_research_serving --partition=preemptable --time=01:10:00 --job-name=chonk-admission"
elif [[ "$pair_kind" == fixed-admitted ]]; then
    resources="--account=d_research_serving --partition=preemptable --time=00:55:00 --job-name=chonk-fixed-batch"
elif [[ "$pair_kind" == depth ]]; then
    resources="--account=d_research_serving --partition=preemptable --time=01:30:00 --job-name=chonk-static-depth"
fi
[[ "$edf" =~ ^/[a-zA-Z0-9_.:/-]+$ && "$dependency" =~ ^[0-9]+(:[0-9]+)*$ ]]
[[ -z "$retry_job" || "$retry_job" =~ ^[0-9]+$ ]]
sha=$(git rev-parse HEAD)
branch=$(git branch --show-current)
[[ "$branch" =~ ^[a-zA-Z0-9_./-]+$ ]]
paths=(experiments/chonk-rollout/masked experiments/chonk-rollout/masked_round.py
       experiments/chonk-rollout/import-vllm028.sh)
if [[ "$pair_kind" == replay || "$pair_kind" == fixed-admitted || "$pair_kind" == depth ]]; then
    paths+=(experiments/chonk-rollout/compact-v028 experiments/chonk-rollout/scheduler_samples.py)
elif [[ "$pair_kind" == admission ]]; then
    paths+=(experiments/chonk-rollout/admission_window.py experiments/chonk-rollout/scheduler_samples.py)
fi
if [[ "$pair_kind" == fixed-admitted ]]; then paths+=(experiments/chonk-rollout/fixed_admitted.py); fi
if [[ "$pair_kind" == depth ]]; then paths+=(experiments/chonk-rollout/adaptive-v028); fi
git diff --quiet HEAD -- "${paths[@]}"
git archive "$sha" "${paths[@]}" | ssh clariden1 "
set -eu
umask 077
root=/iopsstor/scratch/cscs/\$USER/chonk-v02-masked
dest=\$root/source/$sha
mkdir -p \"\$root/source\"
tmp=\$(mktemp -d \"\$root/source/.stage-XXXXXXXX\")
tar -xf - -C \"\$tmp\"
exec 9>\"\$root/source/.lock\"
flock 9
if ! test -d \"\$dest\"; then mv -T \"\$tmp\" \"\$dest\"; else diff -qr \"\$tmp\" \"\$dest\"; rm -r -- \"\$tmp\"; fi"
ssh clariden1 "
set -eu
umask 077
root=/iopsstor/scratch/cscs/\$USER/chonk-v02-masked
dest=\$root/source/$sha
mkdir -p \"\$root/submissions\"
tag=\$(sha256sum '$edf' | cut -d' ' -f1)
pair=\$root/submissions/$sha-\$tag-$pair_kind
exec 9>\"\$pair.lock\"
flock 9
if test -s \"\$pair.id\"; then
    prev=\$(cat \"\$pair.id\")
    if test -z '$retry_job' || test \"\$prev\" != '$retry_job'; then echo \"\$prev\"; exit 0; fi
    state=\$(sacct -Xnj \"\$prev\" -o State -P | head -1)
    case \"\$state\" in FAILED*|CANCELLED*|TIMEOUT*|NODE_FAIL*|OUT_OF_MEMORY*|PREEMPTED*) ;; *) echo \"Job \$prev has state \$state\" >&2; exit 1 ;; esac
    mv \"\$pair.id\" \"\$pair.\$prev.id\"
fi
cp '$edf' \"\$pair.toml\"
export CHONK_PAIR='$pair_kind' CHONK_EDF=\$pair.toml CHONK_SOURCE='$sha' CHONK_BRANCH='$branch'
cd \"\$dest\"
# Slurm drops completed jobs from the active controller after MinJobAge.
# Preserve their accounting status and only attach live dependencies.
remaining=''
for dep in \$(echo '$dependency' | tr : ' '); do
    status=\$(sacct -Xnj \"\$dep\" -o State -P | head -1)
    printf '%s %s\\n' \"\$dep\" \"\$status\" >> \"\$pair.dependencies\"
    if [[ \"\$status\" != COMPLETED ]]; then
        remaining=\${remaining:+\$remaining:}\$dep
    fi
done
dep_args=()
if [[ -n \$remaining ]]; then dep_args=(--dependency=afterok:\$remaining --kill-on-invalid-dep=yes); fi
sbatch $resources --parsable \"\${dep_args[@]}\" --export=ALL --output=\"\$root/paired-%j.log\" experiments/chonk-rollout/masked/paired.sbatch > \"\$pair.id\"
cat \"\$pair.id\""
