#!/usr/bin/env bash
# Submit a paired, exclusive 4-GH200 Clariden allocation from a pinned source archive.
set -euo pipefail

CODE="$(cd "$(dirname "$0")/../../.." && pwd)"
ROOT="$(cd "${1:?usage: submit.sh CAMPAIGN smoke}" && pwd)"
STAGE="${2:?launch stage required}"
PARTITION="${PAIRED_PARTITION:-debug}"
LIMIT="${PAIRED_TIME:-01:30:00}"
ACCOUNT="${PAIRED_ACCOUNT:-d_research_serving}"

case "$CODE" in
  /iopsstor/* | /capstor/*) ;;
  *) echo "source archive must be on /iopsstor or /capstor" >&2; exit 2 ;;
esac
test -f "$ROOT/environment.toml"
test -f "$ROOT/preflight.json"
(cd "$CODE" && sha256sum --quiet -c SOURCE_MANIFEST)
REVISION="$(cat "$CODE/REVISION")"
BRANCH="$(cat "$CODE/SOURCE_BRANCH")"
RUNNER="$CODE/experiments/system-70b/dspark-paired/run-paired.py"
mkdir -p "$ROOT/launch"
LAUNCH="$ROOT/launch/$STAGE"
mkdir "$LAUNCH"
ENVIRONMENT="$ROOT/environment.toml"

cat > "$LAUNCH/job.sh" <<JOB
#!/usr/bin/env bash
#SBATCH --job-name=pair70b-$STAGE
#SBATCH --account=$ACCOUNT
#SBATCH --partition=$PARTITION
#SBATCH --time=$LIMIT
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=$LAUNCH/job.out
set -euo pipefail
umask 077
echo "job=\${SLURM_JOB_ID} nodes=\${SLURM_JOB_NODELIST} started=\$(date -u +%FT%TZ)" > "$LAUNCH/slurm.txt"
srun --overlap --nodes=1 --ntasks=1 nvidia-smi \\
  --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw,clocks.sm \\
  --format=csv,noheader,nounits -lms 1000 > "$LAUNCH/gpu.csv" 2> "$LAUNCH/gpu.err" &
SAMPLER=\$!
trap 'kill "\$SAMPLER" 2>/dev/null || true' EXIT
CACHE="$ROOT/cache/\${SLURM_JOB_ID}"
mkdir -p "\$CACHE"
srun --overlap --nodes=1 --ntasks=1 --cpus-per-task=64 --environment="$ENVIRONMENT" \\
  env PYTHONNOUSERSITE=1 SWEEP_CACHE_ROOT="\$CACHE/vllm" TRITON_CACHE_DIR="\$CACHE/triton" \\
  FLASHINFER_WORKSPACE_BASE="\$CACHE/flashinfer" XDG_CACHE_HOME="\$CACHE/xdg" \\
  CUDA_CACHE_PATH="\$CACHE/cuda" bash -c \\
  'export PYTHONPATH="$CODE/src:\${PYTHONPATH:-}"; exec python3 "$RUNNER" "$STAGE" --campaign "$ROOT" --output "$ROOT/$STAGE"'
JOB
bash -n "$LAUNCH/job.sh"
{
  printf '%s\n' "branch=$BRANCH" "revision=$REVISION" "checkout=$CODE" "account=$ACCOUNT" \
    "partition=$PARTITION" "time=$LIMIT"
  printf 'submit: '; printf '%q ' "$0" "$@"; printf '\n'
} > "$LAUNCH/launch.txt"
if [ "${VALIDATE_ONLY:-0}" = 1 ]; then
  printf 'validated %s\n' "$LAUNCH/job.sh"
  exit 0
fi
JOB="$(sbatch --parsable --comment "dspark-paired-70b" "$LAUNCH/job.sh")"
printf 'job=%s\n' "$JOB" | tee -a "$LAUNCH/launch.txt"
