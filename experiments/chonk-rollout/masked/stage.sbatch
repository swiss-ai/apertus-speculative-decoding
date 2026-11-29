#!/bin/bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=8 --time=01:30:00
#SBATCH --job-name=chonk-v02-stage
set -euo pipefail
umask 077
root=/iopsstor/scratch/cscs/$USER/chonk-v02-masked
project=/capstor/store/cscs/swissai/infra01
target=$project/apertus_checkpoints/v2/hf/chonk/posttraining/chonk-lc-16k-v0.2-iter_0018315
drafter=$project/speculative-decoding/DSpark_Apertus_2_Chonk/dspark_chonk-sft-v0.2-iter18315_dapo-regen-full_2026-11-24_full_e5end
mkdir -p "$root/checkpoints"
exec 9>"$root/checkpoints/.lock"
flock 9
for spec in "$target" "$drafter"; do
    name=${spec##*/}
    final="$root/checkpoints/$name"
    if [[ -f "$final/staged.sha256" ]]; then
        echo "Verified input already staged: $final"
        continue
    fi
    stage=$(mktemp -d "$root/checkpoints/.$name-$SLURM_JOB_ID.XXXXXX")
    echo "Copying $name to $stage"
    (
        cd "$spec"
        find . -maxdepth 1 -type f -print0 | xargs -0 -P 8 -I '{}' cp -- '{}' "$stage/"
        find . -maxdepth 1 -type f -printf '%P\0' | LC_ALL=C sort -z | xargs -0 -P 8 -n 1 sha256sum | LC_ALL=C sort -k 2 > "$stage/.hashes"
    )
    (
        cd "$stage"
        if [[ -f SHA256SUMS ]]; then sha256sum -c SHA256SUMS; fi
        xargs -0 -P 8 -n 1 sha256sum < <(find . -maxdepth 1 -type f ! -name '.hashes' ! -name '.copied' -printf '%P\0') | LC_ALL=C sort -k 2 > .copied
        cmp .hashes .copied
        mv .hashes staged.sha256
        rm .copied
        sha256sum staged.sha256
    )
    mv -T "$stage" "$final"
    echo "Verified $final"
done
