#!/usr/bin/env bash
# Submit from the archived source on the appropriate system login node. Use
# MODE=assemble on Clariden, MODE=scan/train/validate/export on Beverin. prepare-trainer only
# reads the historical runtime to make an independent copy of the pinned code.
set -euo pipefail
umask 007
code="$(cd "$(dirname "$0")/../../../.." && pwd)"
scripts="${code}/methods/dspark/train/thinking-on"
campaign="${CAMPAIGN:-/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04}"
scratch="/iopsstor/scratch/cscs/${USER}/apertus-70b-thinking-dec04"
spec_commit=7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00
trainer="${scratch}/trainer-${spec_commit}"
deps="${scratch}/trainer-deps"
py=python3
work="${campaign}/training"
mkdir -p "${campaign}/provenance" "${scratch}" "${work}/logs"
case "${MODE:?prepare-trainer, assemble, scan, train, validate or export}" in
prepare-trainer)
    ref="${code}/results/70b/dspark/beverin-32n-alps-1epoch-20261101/checkpoints/speculators.patch"
    echo "f200e98394a23394f335184e0222458be657c11166015af71c69b83a57514500  ${ref}" | sha256sum -c
    exec 9>"${scratch}/prepare-trainer.lock"
    flock 9
    if [[ ! -d "${trainer}" ]]; then
        temp="$(mktemp -d "${scratch}/spec-init.XXXXXX")"
        # Git transports tracked objects only. The previous training checkout
        # may also contain unrelated core dumps and active run artifacts.
        git init -q "${temp}"
        git -C "${temp}" fetch --depth=1 --no-tags \
            "file:///iopsstor/scratch/cscs/${USER}/beverin-feasibility/speculators-7046ac6-provenance" "${spec_commit}"
        git -C "${temp}" checkout -q --detach FETCH_HEAD
        git -C "${temp}" apply "${ref}"
        mv -T "${temp}" "${trainer}"
    fi
    [[ "$(git -C "${trainer}" rev-parse HEAD)" == "${spec_commit}" ]]
    git -C "${trainer}" apply --reverse --check "${ref}"
    git -C "${trainer}" diff --binary HEAD > "${campaign}/provenance/trainer-speculators.patch"
    mkdir -p "${deps}/speculators-0.9.0.dev36.dist-info"
    printf 'Metadata-Version: 2.1\nName: speculators\nVersion: 0.9.0.dev36\n' \
        > "${deps}/speculators-0.9.0.dev36.dist-info/METADATA"
    ;;
assemble)
    dep=()
    [[ -z "${DEPENDENCY:-}" ]] || dep=("--dependency=${DEPENDENCY}" --kill-on-invalid-dep=yes)
    exec 9>"${work}/submit-assemble.lock"
    flock 9
    [[ ! -e "${campaign}/matched" ]]
    [[ -z "$(squeue --me -h -n opb70b-match -o '%i')" ]]
    export CAMPAIGN="${campaign}" SCRATCH_BUILD="${scratch}/matched-build" SOURCE_TREE="${code}"
    export HF_HOME="${scratch}/hf-cache" HF_DATASETS_CACHE="${scratch}/hf-cache/datasets"
    sbatch --parsable -A infra01 -p normal -N1 -n1 -c72 -t 12:00:00 -J opb70b-match \
        -o "${campaign}/provenance/assemble-%j.out" "${dep[@]}" --wrap \
        'set -eu; umask 007; /users/faruk_zahiragic/miniconda/bin/python "$SOURCE_TREE/methods/dspark/train/thinking-on/assemble_cohorts.py" --campaign "$CAMPAIGN" --out "$CAMPAIGN/matched" --cache "$SCRATCH_BUILD"'
    ;;
scan|train|validate|export)
    case "${ARM:?on-only or mixed}" in on-only|mixed) ;; *) exit 2;; esac
    name="opb70b-dec04-${ARM}"
    report="${campaign}/matched/comparison.json"
    test -s "${report}"
    # Validation shares the training checkpoint, job name and submission lock.
    lock_mode="${MODE}"
    if [[ "${MODE}" == validate ]]; then
        [[ "${ARM}" == on-only && "${CHAIN:-1}" == 1 && "${VALIDATION_SCAN_JOB:?}" =~ ^[0-9]+$ ]]
        lock_mode=train
    fi
    exec 9>"${work}/submit-${lock_mode}-${ARM}.lock"
    flock 9
    if [[ "${MODE}" == scan ]]; then
        export RUN_FOLDER="${work}/runs/${name}" SOURCE_TREE="${code}"
        sbatch --parsable -A infra01 -p mi300 -N1 -n1 -c8 -t 01:00:00 -J "opb70b-scan-${ARM}" \
            -o "${campaign}/provenance/final-scan-${ARM}-%j.out" --wrap \
            'set -eu; umask 007; srun --ntasks=1 --environment="$SOURCE_TREE/methods/dspark/beverin/env-vllm-alps.toml" python3 "$SOURCE_TREE/methods/dspark/beverin/scan_checkpoint.py" --checkpoint "$RUN_FOLDER/checkpoints/0" --output "$RUN_FOLDER/deployments/scan-$SLURM_JOB_ID/finiteness-scan.json" --hash'
        exit
    fi
    if [[ "${MODE}" == export ]]; then
        [[ ! -e "${campaign}/heads/${ARM}" ]]
        export CAMPAIGN="${campaign}" RUN_FOLDER="${work}/runs/${name}" SOURCE_TREE="${code}" ARM
        sbatch --parsable -A infra01 -p mi200 -N1 -n1 -c8 -t 01:30:00 -J "opb70b-export-${ARM}" \
            -o "${campaign}/provenance/export-${ARM}-%j.out" --wrap \
            'set -eu; umask 007; srun --ntasks=1 --environment="$SOURCE_TREE/methods/dspark/beverin/env-vllm-alps.toml" python3 "$SOURCE_TREE/methods/dspark/train/thinking-on/export_training.py" --campaign "$CAMPAIGN" --arm "$ARM" --run "$RUN_FOLDER"'
        exit
    fi
    active="$(squeue --me -h -n "dspark-70b-${name}" -o '%i')"
    [[ -z "${active}" ]]
    test ! -e "${work}/runs/${name}/checkpoints/single-epoch-complete.json"
    unset BEVERIN_VALIDATION_SCAN BEVERIN_VALIDATION_SCAN_SHA256
    if [[ "${MODE}" == validate ]]; then
        scan="${work}/runs/${name}/deployments/scan-${VALIDATION_SCAN_JOB}/finiteness-scan.json"
        test -s "${scan}"
        export BEVERIN_VALIDATION_SCAN="${scan}"
        BEVERIN_VALIDATION_SCAN_SHA256="$(sha256sum "${scan}" | cut -d' ' -f1)"
        export BEVERIN_VALIDATION_SCAN_SHA256
    fi
    test -d "${trainer}/.git"
    test "$("${py}" "${scripts}/smoke_binding.py" verify "${RUNTIME_SMOKE:?}" "${code}")" = "${RUNTIME_SMOKE_SHA256:?}"
    cp "${RUNTIME_SMOKE}/result.json" "${work}/runtime-admission-${ARM}.json"
    export RUN_ID="${name}" WORK="${work}" DATA="${campaign}/matched/${ARM}"
    export SPECULATORS="${trainer}" SIDE_DEPS="${deps}"
    export DSPARK_TRAIN_PACKS="${DATA}/training-packs.npz"
    TRAIN_DATA_RATIO="$("${py}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["train_data_ratio"])' "${report}")"
    BEVERIN_EXPECTED_EPOCH_STEPS="$("${py}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["expected_optimizer_steps"])' "${report}")"
    export TRAIN_DATA_RATIO BEVERIN_EXPECTED_EPOCH_STEPS
    export NODES=16 SEQ=8192 ANCHORS=512 EPOCHS=1 LR=6e-4
    export BEVERIN_ALPS=1 BEVERIN_SINGLE_EPOCH=1 DSPARK_DTENSOR_ALLGATHER=1 LAYERS='1 20 39 58 77'
    export EXTRACT_MEM=0.62 EXTRACT_FLAGS='--api-server-count 1 --renderer-num-workers 1'
    export WORKERS=1 PREFETCH=1 BEVERIN_EMPTY_CACHE_ON_SAVE=1
    export BEVERIN_CHECK_ACTIVATIONS=1 BEVERIN_CAPTURE_BAD_BATCH=1 NCCL_DEBUG=WARN
    export BEVERIN_BLAS_BACKEND=cublas CKPT_FREQ=0.0078125 BEVERIN_MILESTONE_INTERVAL=4096
    export TIME=24:00:00 STOP_MARGIN=2400 BEVERIN_POST_SCAN=1
    export MAX_ATTEMPTS=1 EXTRACT_START_ATTEMPTS=1 EXTRACT_HEALTH_SECONDS=7200
    export SBATCH_EXTRA=--no-requeue CHAIN="${CHAIN:-1}"
    if [[ "${MODE}" == validate ]]; then
        "${py}" "${code}/methods/dspark/beverin/single_epoch.py" \
          --checkpoints "${work}/runs/${name}/checkpoints" \
          --expected-steps "${BEVERIN_EXPECTED_EPOCH_STEPS}" \
          --verify-scan "${BEVERIN_VALIDATION_SCAN}" --metadata-only
        export TIME=10:00:00 BEVERIN_ROLLBACK=0 BEVERIN_DISABLE_INTERRUPT_SAVE=1
        export BEVERIN_CHECKPOINT_RING=1
    fi
    export DATA_PROVENANCE="${work}/data-provenance-${ARM}"
    mkdir -p "${DATA_PROVENANCE}"
    cp "${report}" "${DATA}/dataset-manifest.json" "${DATA_PROVENANCE}/"
    unset MAX_STEPS BEVERIN_SEGMENT_STEPS BEVERIN_PILOT_RESUME BEVERIN_PROFILE_STEPS
    bash "${code}/methods/dspark/beverin/submit-train.sh"
    ;;
*) exit 2;;
esac
