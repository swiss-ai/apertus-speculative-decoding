#!/usr/bin/env bash
#SBATCH --account=infra01
#SBATCH --partition=xfer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=00:55:00
#SBATCH --no-requeue

# Based on experiments/chonk-rollout/{pull,pack}_arm64_image.sbatch at be8f0c14c.
set -euo pipefail
umask 077

root="${1:?persistent nightly staging directory}"
tools="${2:?directory with the x86 crane, squashfs tools and Enroot helpers}"
digest=2ddc8e63cf5702e9d991c1e7f672d09eab99e667be19a0647f2b04586049d83a
ref="docker.io/vllm/vllm-openai@sha256:$digest"
work="$root/pack-$SLURM_JOB_ID"
image="$root/vllm-nightly-94e09ea8-arm64-$SLURM_JOB_ID.sqsh"
mkdir "$work"
cd "$tools"
sha256sum -c enroot.sha256 pack-tools.sha256 > "$work/tools-verification.txt"
sha256sum -c <(sed -n '/  crane$/p' tools.sha256) >> "$work/tools-verification.txt"
printf 'job=%s host=%s oci=%s\n' "$SLURM_JOB_ID" "$HOSTNAME" "$ref" > "$work/provenance.txt"

"$tools/crane" manifest "$ref" > "$work/manifest.json"
printf '%s  %s\n' "$digest" "$work/manifest.json" | sha256sum -c -
"$tools/crane" config "$ref" > "$work/config.json"
test "$(jq -r .architecture "$work/config.json")" = arm64
config_digest="$(jq -r .config.digest "$work/manifest.json")"
printf '%s  %s\n' "${config_digest#sha256:}" "$work/config.json" | sha256sum -c -
mkdir -p "$root/cache"
"$tools/crane" pull --platform linux/arm64 --cache_path "$root/cache" "$ref" "$work/oci.tar"

temp="$work"
local_disk="${TMPDIR:-/tmp}"
if [[ "$(stat -f -c %T "$local_disk")" != tmpfs &&
    $(df -Pk "$local_disk" | tail -1 | awk '{print $4}') -gt 60000000 ]]; then
    temp="$(mktemp -d "$local_disk/vllm-nightly.XXXXXXXX")"
    trap 'rm -rf -- "$temp"' EXIT
fi
rootfs="$temp/rootfs"
mkdir "$rootfs" "$temp/crane-tmp"
export TMPDIR="$temp/crane-tmp"
"$tools/crane" export - - < "$work/oci.tar" | tar --extract --file=- --directory="$rootfs" \
    --preserve-permissions --no-same-owner --delay-directory-restore --no-xattrs
export ENROOT_LIBRARY_PATH="$tools/enroot" ENROOT_CACHE_PATH="$work" ENROOT_CONFIG_PATH="$work"
export ENROOT_TRANSFER_RETRIES=1 ENROOT_CONNECT_TIMEOUT=30 ENROOT_TRANSFER_TIMEOUT=0
shopt -s lastpipe
source "$ENROOT_LIBRARY_PATH/docker.sh"
docker::configure "$rootfs" "$work/config.json" arm64
file -Lb "$rootfs/usr/bin/env" | tee "$work/architecture.txt" | grep -q 'ARM aarch64'

pkg=usr/local/lib/python3.14/dist-packages
registry="$pkg/vllm/model_executor/models/registry.py"
test -f "$rootfs/$registry"
grep -h '^Version:' "$rootfs/$pkg"/vllm-*.dist-info/METADATA > "$work/vllm-version.txt"
grep -h '^Version:' "$rootfs/$pkg"/transformers-*.dist-info/METADATA > "$work/transformers-version.txt"
run_squash() {
    local binary="$1"
    shift
    "$tools/squash/ld-linux-x86-64.so.2" --library-path "$tools/squash" "$tools/squash/$binary" "$@"
}
run_squash mksquashfs "$rootfs" "$image.part" -noappend -all-root -no-progress \
    -processors "$SLURM_CPUS_PER_TASK" -comp zstd -Xcompression-level 1 -no-xattrs
run_squash unsquashfs -stat "$image.part" > "$work/squashfs-stat.txt"
for path in etc/environment etc/rc "$registry"; do
    run_squash unsquashfs -cat "$image.part" "$path" | cmp - "$rootfs/$path"
done
mv "$image.part" "$image"
sha256sum "$image" | tee "$work/image.sha256"
