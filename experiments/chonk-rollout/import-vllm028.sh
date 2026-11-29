#!/usr/bin/env bash
# Stage the upstream ARM64 vLLM base for the archived Apertus 2 overlay.
#SBATCH --account=infra01
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
set -euo pipefail
umask 027

root=${1:?pass an existing private staging directory}
digest=sha256:2a7cde230b59f3ce6cab33dd245ba6bee41aa87b38c9fe84f966ff24016813ce
destination=$root/vllm-0.28.0-arm64-${digest#sha256:}
if [[ -d "$destination" ]]; then
    (cd "$destination" && sha256sum --check SHA256SUMS)
    exit 0
fi
work=$(mktemp -d "$root/import-${SLURM_JOB_ID:-local}-XXXXXXXX")
export ENROOT_CACHE_PATH="$root/enroot-cache"
export ENROOT_TEMP_PATH="$work/tmp"
export ENROOT_MAX_PROCESSORS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH" "$work/ready"
echo "Importing docker.io/vllm/vllm-openai@$digest"
cd "$work/ready"
[[ $(uname -m) == aarch64 ]] || { echo "Use a native ARM64 Enroot host for this import" >&2; exit 1; }
enroot import -o image.sqsh "docker://docker.io/vllm/vllm-openai@$digest"
unsquashfs -stat image.sqsh > squashfs.txt
echo "docker.io/vllm/vllm-openai@$digest" > source.txt
sha256sum image.sqsh source.txt > SHA256SUMS
cd "$root"
mv -Tn "$work/ready" "$destination"
cat "$destination/SHA256SUMS"
