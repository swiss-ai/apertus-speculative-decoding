#!/bin/bash
# Submit from a committed local checkout. Only this diagnostic bundle is staged.
set -euo pipefail
umask 077
serial_job=${1:-4067370}
[[ "$serial_job" =~ ^[0-9]+$ ]]
partition=${CHONK_PREFIX_PARTITION:-debug}
case "$partition" in
    debug) wall=01:30:00 ;;
    normal) wall=02:00:00 ;;
    *) echo "Unknown prefix diagnostic partition: $partition" >&2; exit 2 ;;
esac

tool=experiments/chonk-rollout/long-v028/forced_prefix
cd "$(dirname "$(realpath "$0")")/../../../.."
sha=$(git rev-parse HEAD)
branch=$(git branch --show-current)
[[ "$sha" =~ ^[0-9a-f]{40}$ && "$branch" =~ ^[a-zA-Z0-9_./-]+$ ]]
paths=("$tool" experiments/kda-recovery/check_trained_prefixes.py
       experiments/chonk-rollout/{import-vllm028.sh,archive_live.sbatch})
git diff --quiet HEAD -- "${paths[@]}"
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT
git archive --format=tar "$sha" "${paths[@]}" > "$archive"
[[ $(git get-tar-commit-id < "$archive") == "$sha" ]]
archive_sha=$(sha256sum "$archive" | cut -d' ' -f1)

ssh clariden1 "
set -eu
umask 077
source_root=/iopsstor/scratch/cscs/\$USER/chonk-v02-masked/diagnostic-source
dest=\$source_root/$sha
mkdir -p \"\$source_root\"
stage=\$(mktemp -d \"\$source_root/.stage-XXXXXXXX\")
trap 'rm -rf -- \"\$stage\"' EXIT
cd \"\$stage\"
cat > source.tar
printf '%s  source.tar\\n' '$archive_sha' > source.tar.sha256
sha256sum -c source.tar.sha256
printf '%s\\n' '$sha' > diagnostic-commit.txt
printf '%s\\n' '$branch' > diagnostic-branch.txt
mkdir files
tar -xf source.tar -C files
(cd files && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > source-files.sha256
exec 9>\"\$source_root/.lock\"
flock 9
if test -d \"\$dest\"; then
    diff -qr \"\$stage\" \"\$dest\"
else
    mv -T \"\$stage\" \"\$dest\"
fi" < "$archive"

ssh clariden1 "
set -eu
umask 077
root=/iopsstor/scratch/cscs/\$USER/chonk-v02-masked
bundle=\$root/diagnostic-source/$sha
serial=\$root/run-$serial_job
test -s \"\$serial/complete-time.txt\"
grep -Fxq serial \"\$serial/long-block.txt\"
sbatch --parsable --partition='$partition' --time='$wall' --output=\"\$root/paired-%j.log\" \\
    \"\$bundle/files/$tool/run.sbatch\" \"\$bundle\" '$serial_job'"
