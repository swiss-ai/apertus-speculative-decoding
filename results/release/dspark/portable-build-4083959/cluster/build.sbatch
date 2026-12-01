#!/usr/bin/env bash
set -euo pipefail
umask 027
cd "$BUILD_OUT"
hostname
uname -m
podman --version
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -4
sha256sum "$BUILD_CONTEXT/.dockerignore" "$BUILD_CONTEXT/serving/release/Dockerfile" "$BUILD_CONTEXT/serving/release/serve-dspark.sh"
store=$(mktemp -d /dev/shm/dspark-card-build.XXXXXXXX)
pc=(podman --root "$store/root" --runroot "$store/run")
# Only this allocation uses the temporary store, including its mounts.
cleanup() { "${pc[@]}" system prune -a -f >/dev/null 2>&1 || true; rm -rf -- "$store"; }
trap cleanup EXIT
tag="localhost/apertus-dspark-vllm:release-${SLURM_JOB_ID}"
"${pc[@]}" build --network=host --platform linux/arm64 --iidfile "$BUILD_OUT/image.id" -f "$BUILD_CONTEXT/serving/release/Dockerfile" -t "$tag" "$BUILD_CONTEXT"
"${pc[@]}" inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$tag" | tee build-id.txt
"${pc[@]}" run --rm --entrypoint bash "$tag" -ec 'test -x /usr/local/bin/serve-dspark; bash -n /usr/local/bin/serve-dspark; sha256sum /usr/local/bin/serve-dspark /opt/apertus-dspark/patches/*.patch; for patch in /opt/apertus-dspark/patches/*.patch; do git -C /workspace/vllm apply -p3 --reverse --check "$patch"; done' | tee verify.txt
