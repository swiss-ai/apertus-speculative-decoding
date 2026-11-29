#!/bin/bash
#SBATCH --account=infra01 --partition=debug --nodes=1 --ntasks=1 --cpus-per-task=128 --gpus-per-node=4
#SBATCH --time=01:30:00 --job-name=chonk-v02-mask --exclude=nid007666 --no-requeue
set -euo pipefail
umask 077
: "${CHONK_SOURCE:?commit}" "${CHONK_BRANCH:?branch}" "${CHONK_EDF:?absolute path to EDF}"
root=/iopsstor/scratch/cscs/$USER/chonk-v02-masked
source="$root/source/$CHONK_SOURCE"
project=/capstor/store/cscs/swissai/infra01/speculative-decoding
handover="$project/Chonk_DAPO_rollout_traces_2026-11"
target="$root/checkpoints/chonk-lc-16k-v0.2-iter_0018315"
drafter="$root/checkpoints/dspark_chonk-sft-v0.2-iter18315_dapo-regen-full_2026-11-24_full_e5end"
test -s "$target/staged.sha256" && test -s "$drafter/staged.sha256"
run="$root/run-$SLURM_JOB_ID"
mkdir "$run" "$run/launch"
cd "$run"
printf 'branch=%s\ncommit=%s\njob=%s\nnode=%s\n' "$CHONK_BRANCH" "$CHONK_SOURCE" "$SLURM_JOB_ID" "$(hostname)" > launch.txt
cp "$source"/experiments/chonk-rollout/masked/{serve-arm.sh,paired.sbatch,stage.sbatch,submit.sh} "$run/launch/"
cp "$source/experiments/chonk-rollout/import-vllm028.sh" "$source/experiments/chonk-rollout/masked_round.py" "$handover/launcher/apertus2_overlay.sh" "$run/launch/"
cp "$CHONK_EDF" "$run/environment.toml"
cp "$handover/prompts/dapo_round_prompts_high.json" "$run/prompts.json"
cp "$handover"/overlay*.tar.gz "$run/overlay.tar.gz"
echo "a703970f3636786c57123e81c56e8d847d99b2e322b6417b8ef165ce02755c45  overlay.tar.gz" | sha256sum -c -
cp -r "$handover/overlay_vllm0.28.0_apertus2" "$run/"
cp "$target/staged.sha256" target.sha256
cp "$drafter/staged.sha256" drafter.sha256
arms=(plain dspark-k3)
if [[ "${CHONK_PAIR:-mask}" == replay ]]; then
    arms=(recover snapshot)
    plain_reference="$root/run-4065528/plain-smoke/greedy"
    test -s "$plain_reference/capture.json"
    printf '%s\n' "$plain_reference" > "$run/plain-reference.txt"
    sha256sum "$plain_reference"/{capture,repeat-0,repeat-1}.json > "$run/plain-reference.sha256"
    cp -r "$source/experiments/chonk-rollout/compact-v028" "$run/launch/"
    cp "$source/experiments/chonk-rollout/scheduler_samples.py" "$run/launch/"
fi
if [[ "${CHONK_PAIR:-mask}" == admission ]]; then
    arms=(admission-plain admission-k3 admission-k4 admission-k5 admission-k7)
    cp "$source"/experiments/chonk-rollout/{admission_window.py,scheduler_samples.py} "$run/launch/"
fi
if [[ "${CHONK_PAIR:-mask}" == fixed-admitted ]]; then
    arms=(snapshot recover)
    cp -r "$source/experiments/chonk-rollout/compact-v028" "$run/launch/"
    cp "$source"/experiments/chonk-rollout/{scheduler_samples.py,fixed_admitted.py} "$run/launch/"
fi
if [[ "${CHONK_PAIR:-mask}" == depth ]]; then
    arms=(depth-k2 depth-k1 depth-k3)
    cp -r "$source/experiments/chonk-rollout/compact-v028" "$run/launch/"
    cp "$source/experiments/chonk-rollout/scheduler_samples.py" "$source/experiments/chonk-rollout/adaptive-v028/verify_depth.py" "$run/launch/"
fi
if [[ "${CHONK_PAIR:-mask}" == long ]]; then
    cp -r "$source/experiments/chonk-rollout/compact-v028" "$run/launch/"
    cp "$source/experiments/chonk-rollout/"{admission_window.py,archive_live.sbatch,fixed_admitted.py,scheduler_samples.py,adaptive-v028/verify_depth.py,long/provenance.py} "$run/launch/"
    cp "$source/experiments/chonk-rollout/long/submit.sh" "$run/launch/long-submit.sh"
    cp "$source/experiments/kda-recovery/check_trained_prefixes.py" "$run/launch/"
    case "${CHONK_LONG_BLOCK:?long-study block}" in
        smoke|round-6-r0) arms=(compact-k3 snapshot-k5 compact-k5 snapshot-k7 compact-k7) ;;
        serial) arms=(plain-long compact-k3 snapshot-k5 compact-k5 snapshot-k7 compact-k7) ;;
        round-6-r1) arms=(compact-k7 snapshot-k7 compact-k5 snapshot-k5 compact-k3) ;;
        round-0-r0) arms=(snapshot-k5 compact-k5 snapshot-k7 compact-k7 compact-k3) ;;
        round-2-r0) arms=(compact-k5 snapshot-k7 compact-k7 compact-k3 snapshot-k5) ;;
        round-4-r0) arms=(snapshot-k7 compact-k7 compact-k3 snapshot-k5 compact-k5) ;;
        *) exit 2 ;;
    esac
    printf '%s\n' "$CHONK_LONG_BLOCK" > long-block.txt
    printf '%s\n' "${arms[@]}" > arm-order.txt
    if [[ "$CHONK_LONG_BLOCK" == round-* ]]; then
        [[ "${CHONK_LONG_SMOKE_JOB:?validated smoke job ID}" =~ ^[0-9]+$ ]]
        smoke="$root/run-$CHONK_LONG_SMOKE_JOB"
        test -s "$smoke/complete-time.txt"
        [[ $(cat "$smoke/long-block.txt") == smoke ]]
        grep -Fx "commit=$CHONK_SOURCE" "$smoke/launch.txt"
        cmp "$smoke/environment.toml" environment.toml
        printf '%s\n' "$CHONK_LONG_SMOKE_JOB" > long-smoke-job.txt
    fi
    sha256sum -c - <<'HASHES' > pinned-inputs-check.txt
0986eed2db25da5bb6465f1c51520efa6492654cace8b2841e10ff7827e8f207  prompts.json
c83c2aa094c445e1aaaf0c31ccd7291cf5b6065e2dff5316bf00a3da56d7fee8  target.sha256
18cba825daf0e41c39489cda24b472ef8ad3eaad7987773643b7aa30c7a76db9  drafter.sha256
HASHES
    nvidia-smi --query-gpu=name --format=csv,noheader > gpu-names.txt
    [[ $(wc -l < gpu-names.txt) == 4 && $(grep -c GH200 gpu-names.txt) == 4 ]]
fi
find launch -type f -print0 | sort -z | xargs -0 sha256sum > launch.sha256
sha256sum launch.sha256 prompts.json environment.toml target.sha256 drafter.sha256 overlay.tar.gz > inputs.sha256
find overlay_vllm0.28.0_apertus2 -type f -print0 | sort -z | xargs -0 sha256sum > applied-overlay.sha256
scontrol show job "$SLURM_JOB_ID" > slurm.txt
nvidia-smi -q > gpus.txt
image=$(awk -F'"' '/^[[:space:]]*image[[:space:]]*=/ {print $2; exit}' environment.toml)
if [[ "$image" = /* && ! -f "$image" ]]; then
    echo "Materializing the pinned vLLM base on $(hostname) at $(date -u --iso-8601=seconds)"
    bash "$run/launch/import-vllm028.sh" "/iopsstor/scratch/cscs/$USER/chonk-v02-images" > "$run/import.log" 2>&1
    echo "Container ready at $(date -u --iso-8601=seconds)"
fi
if [[ "${CHONK_PAIR:-mask}" == long ]]; then
    sha256sum "$image" > image.sha256
    [[ $(cut -d' ' -f1 < image.sha256) == 088fd67128e36a6635bf2c29b3dbfffdc1f63ca2ee685fdf3b399baa37235e5c ]]
elif [[ -f "$image" ]]; then
    sha256sum "$image" > image.sha256 &
    hashpid=$!
else
    [[ "$image" =~ @sha256:[a-f0-9]{64}$ ]] || { echo "Unpinned image $image"; exit 1; }
    echo "$image" > image-digest.txt
fi
unset SLURM_EXPORT_ENV
status=0
for arm in "${arms[@]}"; do
    echo "Starting $arm on $(hostname) at $(date -u --iso-8601=seconds)"
    code=0
    srun --export=ALL --kill-on-bad-exit=1 --environment="$run/environment.toml" -n 1 bash "$run/launch/serve-arm.sh" "$run" "$arm" || code=$?
    echo "$arm $code" >> "$run/arm-status.txt"
    if ((code)); then
        status=1
        case "${CHONK_PAIR:-mask}" in replay|depth) break ;; esac
    fi
done
if [[ -n "${hashpid:-}" ]]; then wait "$hashpid"; fi
if ((status)); then exit "$status"; fi
date -u --iso-8601=seconds > complete-time.txt
