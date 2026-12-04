#!/usr/bin/env bash
# Run on a Clariden login node from an extracted, verified git archive.
set -euo pipefail
root=${1:?dedicated scratch root}
test -s SOURCE_REVISION && test -f environment.toml
mkdir -p "$root/runs"
cmd=(sbatch --parsable --account=d_research_serving --partition=debug --nodes=1
     --ntasks=1 --gpus-per-node=4 --time=00:30:00 --job-name=dscale-qwen-dvl
     --environment="$PWD/environment.toml" --chdir="$PWD" --output="$root/runs/%j.out"
     experiments/dscale/run.sh "$root")
job=$("${cmd[@]}")
printf '%q ' "${cmd[@]}" > "$root/runs/$job.launch"
echo >> "$root/runs/$job.launch"
scontrol show job "$job" > "$root/runs/$job.submission"
echo "$job"
