#!/bin/bash
#SBATCH --job-name=opb70b-restore-21460
#SBATCH --account=infra01
#SBATCH --partition=debug
#SBATCH --time=00:25:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --no-requeue
# Submit from a fresh directory via scheduler-bin/sbatch with --export=ALL,...
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 GIT_OPTIONAL_LOCKS=0
project=/capstor/store/cscs/swissai/infra01
root="$project/speculative-decoding/dspark-opb-70b-thinking-on-dec04"
study="$root/ten-epoch-dec22"
run="$study/training/runs/opb70b-on-10ep-dec22"
traincode="/iopsstor/scratch/cscs/$USER/apertus-70b-thinking-dec04"
src="$traincode/src/${PROBE_REVISION:?}"
campaign="$src/experiments/train-70b/dspark-thinking-on-10ep-20261219"
scripts="$src/methods/dspark/train/thinking-on"
export SPECULATORS="$traincode/trainer-7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00"
export SIDE_DEPS="$traincode/trainer-deps" DATA="$root/matched/on-only"
export DSPARK_TRAIN_PACKS="$DATA/training-packs.npz"
export TARGET_MODEL="$project/hf_models/models/swiss-ai/Apertus-v1.5-70B"
out="${SLURM_SUBMIT_DIR:?}"
[[ "$out" == "$study/clariden-restore-21460-$PROBE_REVISION" ]]
cd "$out"

if [[ "${1:-}" == inside ]]; then
    # The only writable project mount is this diagnostic's output directory.
    tmp=$(mktemp -d /tmp/dspark-restore-XXXXXXXX)
    export HOME="$tmp" PIP_CACHE_DIR="$tmp/pip" HF_HOME="$tmp/hf" HF_HUB_OFFLINE=1 DO_NOT_TRACK=1
    export VLLM_NO_USAGE_STATS=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
    export REPO_ROOT="$src"
    # shellcheck disable=SC1091
    source "$src/methods/dspark/train/common.sh"
    export PYTHONPATH="$scripts:$src/methods/dspark/beverin:$PYTHONPATH"
    probe="$campaign/clariden_restore.py"
    unset DSPARK_TEN_FROM DSPARK_TEN_PILOT DSPARK_TEN_FINAL_MARKER
    python3 "$probe" inputs "$run" "$out"
    DSPARK_TEN_EPOCH=1 python3 "$src/methods/dspark/beverin/scan_checkpoint.py" \
        --hash --checkpoint "$run/checkpoints/0" --output "$out/finiteness-scan.json"
    if ! python3 -c 'import datasets, pyarrow, pandas, multiprocess, xxhash, dateutil, dill, six'; then
        # The original ARM side packages aged out. Use only node-local installs.
        mkdir wheels
        python3 -m pip download -q --disable-pip-version-check --no-deps --only-binary=:all: \
            -d wheels datasets==5.0.1 multiprocess==0.70.19 pandas==3.0.6 \
            pyarrow==26.0.0 python-dateutil==2.9.0.post0 xxhash==4.0.1 dill==0.4.1 six==1.17.0
        sha256sum wheels/*.whl > wheels.sha256
        python3 -m pip install -q --no-index --no-deps --target "$tmp/deps" wheels/*.whl
        export PYTHONPATH="$tmp/deps:$PYTHONPATH"
    fi
    check_side_deps
    python3 -m pip list --disable-pip-version-check --format=json > packages.json
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 "$scripts/smoke_epochs.py" \
        "$tmp/synthetic" > synthetic.log 2>&1
    cp "$tmp/synthetic/result.json" synthetic.json
    torchrun --standalone --nproc-per-node=4 "$probe" restore "$run" "$out"
    exit 0
fi

[[ "$SLURM_JOB_NUM_NODES" == 1 && "$(cat "$src/REVISION")" == "$PROBE_REVISION" ]]
mkdir started
scontrol write batch_script "$SLURM_JOB_ID" launch.sbatch
cmp launch.sbatch "$campaign/clariden-restore.sbatch"
printf '%s %s %s\n' "$SLURM_JOB_ID" "$SLURM_JOB_NODELIST" "$(date -u +%FT%TZ)" > started.txt
cp "$src"/{REVISION,BRANCH,PAYLOAD.sha256} .
python3 "$scripts/ten_preflight.py" source > source.json
git -C "$SPECULATORS" diff --binary HEAD > speculators.patch
cp "$src/results/70b/dspark/thinking-on-10ep-20261222/826445/finish/checkpoint_sha256.txt" .
(cd "$TARGET_MODEL" && sha256sum -c "$out/checkpoint_sha256.txt") > target-check.txt
printf '  "%s",\n' "$out" > mounts.txt
for path in "$run" "$src" "$SPECULATORS" "$SIDE_DEPS" "$DATA" "$TARGET_MODEL"; do
    printf '  "%s:%s:ro",\n' "$path" "$path" >> mounts.txt
done
sed -e 's|{arch}|arm64|g' -e "s|^workdir = .*|workdir = \"$out\"|" \
    -e '/opentela-share/d' -e '/^  "\/users",/d' -e '/^  "\/iopsstor",/d' \
    -e '/^  "\/capstor",/r mounts.txt' -e '/^  "\/capstor",/d' \
    "$src/methods/eagle/configs/train-env.toml" > environment.toml
sha256sum "$(sed -n 's/^image = "\(.*\)"/\1/p' environment.toml)" > container.sha256
srun --ntasks=1 --environment="$out/environment.toml" bash "$campaign/clariden-restore.sbatch" inside
(cd "$src" && sha256sum --quiet -c PAYLOAD.sha256)
python3 - "$run" <<'PY'
import json
import sys
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text())

scan = read("finiteness-scan.json")
reference = read(Path(sys.argv[1]) / "deployments/826445/finiteness-scan.json")
for key in ("checkpoint", "finite", "sha256", "verified_finite_marker"):
    if scan[key] != reference[key]:
        raise ValueError("Clariden scan differs on " + key)
if read("synthetic.json") != dict(complete=True, validated_epochs=10,
                                  resume_steps=[5, 12, 17, 120], verified_rank_updates=120):
    raise ValueError("synthetic resume failed")
for rank in range(4):
    report = read(f"restore-{rank}.json")
    if report["rank"] != rank or report["step"] != 21460:
        raise ValueError("missing restored rank")
PY
date -u +%FT%TZ > finished.txt
