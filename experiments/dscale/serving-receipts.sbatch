#!/usr/bin/env bash
# Run the development lock and its confirmation diagnostic in separate CPU jobs.
set -euo pipefail
umask 027
root=${1:?protected serving root}
phase=${2:?select or confirm}
profile=${3:?completed serving profile root}
freeze=${4:?sealed development freeze.json}
split=${5:?frozen prompt manifest}
development=${6:?certified development capture root}
out=$root/runs/$SLURM_JOB_ID
source=$PWD
mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
cp "$source/"{SOURCE_REVISION,SOURCE_ARCHIVE.sha256,EXACT_SUBMISSION} "$out/"
cp "$source/"{SOURCE_OVERLAY_REVISION,SOURCE_OVERLAY.sha256} "$out/"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
source "$source/experiments/dscale/length/xfer-runtime.sh"
archive=/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/dscale-reproduction-dec04
projection_manifest=$archive/runs/797744/archive-files.sha256
development_manifest=$development/artifacts.sha256

run_logged() {
    printf '%q ' "$@" >> "$out/commands.sh"
    printf '\n' >> "$out/commands.sh"
    "$@"
}

if [[ ! -s $profile/artifacts.sha256 || ! -s $profile/compatibility.json ]]; then
    if [[ $phase != select ]]; then
        printf 'The confirmation diagnostic requires the verified profile from selection.\n' >&2
        exit 1
    fi
    for model in 4b 8b; do
        grep -Fxq "$model profile passed" "$profile/status.txt"
    done
    printf '%s\n' "$profile" > "$out/recovered-profile-source.txt"
    original=$profile
    profile=$out/profile-input
    mkdir "$profile"
    cp -R "$original"/. "$profile/"
    for file in compatibility.json artifacts.sha256; do
        if [[ -e $profile/$file ]]; then
            mv "$profile/$file" "$profile/original-$file"
        fi
    done
    run_logged "$python_bin" experiments/dscale/check_engine_probe.py \
        "$profile" "$profile/compatibility.json"
    (cd "$profile" && find . -type f ! -name artifacts.sha256 -print0 | sort -z | xargs -0 sha256sum > artifacts.sha256)
fi
printf '%s\n' "$profile" > "$out/profile-used.txt"
(cd "$profile" && sha256sum -c artifacts.sha256) > "$out/profile-checks.txt"

for model in 4b 8b; do
    contract=$source/targets/qwen3-$model/contract.json
    fit=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["checkpoint_directory"])' "$freeze" "$model")
    candidate=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["candidate"])' "$freeze" "$model")
    gate=("$python_bin" experiments/dscale/serving_gate.py "$phase"
        --profile "$profile/$model/costs.jsonl" --compatibility "$profile/compatibility.json"
        --study-freeze "$freeze" --split-manifest "$split" --contract "$contract"
        --projection-manifest "$projection_manifest" --development-trace-manifest "$development_manifest")
    case "$phase" in
        select)
            replay=$out/$model-development-replay.json
            run_logged "$python_bin" experiments/dscale/check_profile_replay.py \
                "$profile/$model" "$development/$model" "$fit" "$replay" \
                --model "$model" --study-freeze "$freeze" --development-manifest "$development_manifest"
            run_logged "${gate[@]}" --cohorts "$(dirname "$freeze")" --model "$model" \
                --candidate "$candidate" --replay-diagnostic "$replay" --output "$out/$model-settings.json"
            ;;
        confirm)
            lock=${7:?completed serving selection root}
            confirmation=${8:?confirmation cohort root}
            run_logged "${gate[@]}" --settings "$lock/$model-settings.json" --cohorts "$confirmation" \
                --replay-diagnostic "$lock/$model-development-replay.json" --output "$out/$model-gate.json"
            ;;
        *) exit 2 ;;
    esac
done
cd "$out"
find . -type f ! -name artifacts.sha256 -print0 | sort -z | xargs -0 sha256sum > artifacts.sha256
