#!/usr/bin/env bash
# Submit a paired, exclusive 4-GH200 Clariden allocation from a pinned source archive.
set -euo pipefail

CODE="$(cd "$(dirname "$0")/../../.." && pwd)"
ROOT="$(cd "${1:?usage: submit.sh CAMPAIGN STAGE [BLOCK PARTITION PARTITIONS [SELECTION]]}" && pwd)"
STAGE="${2:?launch stage required}"
ACCOUNT="${PAIRED_ACCOUNT:-d_research_serving}"
PYTHON="${PAIRED_PYTHON:-$HOME/venvs/apertus-bench/bin/python}"
umask 077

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
ENVIRONMENT="$ROOT/environment.toml"
ARGS=(--campaign "$ROOT")
case "$STAGE" in
  smoke)
    PARTITION="${PAIRED_PARTITION:-debug}"
    LIMIT="${PAIRED_TIME:-01:30:00}"
    LAUNCH="$ROOT/launch/$STAGE"
    OUT="$ROOT/$STAGE"
    ;;
  screen | confirm | matched)
    if [ "$STAGE" = matched ]; then test -s "$ROOT/candidate-heads.json"; fi
    PARTITION="${PAIRED_PARTITION:-normal}"
    LIMIT="${PAIRED_TIME:-12:00:00}"
    BLOCK="${3:?block required}"
    NUMBER="${4:-1}"
    TOTAL="${5:-1}"
    test -f "$ROOT/admitted-smoke.json"
    test -f "$CODE/SHARED_REVISION"
    [[ "$BLOCK" =~ ^[1-9][0-9]*$ && "$NUMBER" =~ ^[1-9][0-9]*$ && "$TOTAL" =~ ^[1-9][0-9]*$ ]]
    LAUNCH="$ROOT/launch/$STAGE/block-$BLOCK/partition-$NUMBER"
    OUT="$ROOT/$STAGE/block-$BLOCK/partition-$NUMBER"
    ARGS+=(--block "$BLOCK" --partition "$NUMBER" --partitions "$TOTAL")
    if [[ "$STAGE" == confirm || "$STAGE" == matched ]]; then
      SELECTION="$(realpath "${6:?selection required}")"
      test -f "$SELECTION"
      ARGS+=(--selection "$SELECTION")
    fi
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
ARGS+=(--output "$OUT")
if [ "$STAGE" != smoke ]; then
  PYTHONPATH="$CODE/src" "$PYTHON" "$RUNNER" "$STAGE" "${ARGS[@]}" --validate-only
fi
printf -v RUN_ARGS '%q ' "${ARGS[@]}"
mkdir -p "$(dirname "$LAUNCH")" "$(dirname "$OUT")"
mkdir -p "$LAUNCH"
exec {LAUNCH_LOCK}>"$LAUNCH/.submit.lock"
flock "$LAUNCH_LOCK"
STAGED="$(mktemp "$LAUNCH/job.XXXXXX")"
trap 'rm -f "$STAGED"' EXIT

cat > "$STAGED" <<JOB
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
  'export PYTHONPATH="$CODE/src:\${PYTHONPATH:-}"; exec python3 "$RUNNER" "$STAGE" $RUN_ARGS'
JOB
bash -n "$STAGED"
if [ -e "$LAUNCH/job.sh" ]; then
  cmp -s "$STAGED" "$LAUNCH/job.sh" || { echo "launch configuration changed: $LAUNCH" >&2; exit 2; }
else
  cp "$STAGED" "$LAUNCH/job.sh"
  {
    printf '%s\n' "branch=$BRANCH" "revision=$REVISION" "checkout=$CODE" "account=$ACCOUNT" \
      "partition=$PARTITION" "time=$LIMIT"
    printf 'submit: '; printf '%q ' "$0" "$@"; printf '\n'
  } > "$LAUNCH/launch.txt"
fi
if [ "${VALIDATE_ONLY:-0}" = 1 ]; then
  printf 'validated %s\n' "$LAUNCH/job.sh"
  exit 0
fi
"$PYTHON" "$CODE/experiments/system-70b/dspark-paired/submit-allocation.py" "$LAUNCH" "$OUT"
