#!/bin/bash
#SBATCH --account=infra01
#SBATCH --partition=xfer
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --job-name=chonk-archive-live
# Run once per explicit, terminal serving job. Originals and stderr stay on Clariden.
set -euo pipefail
umask 077
work=${1:?directory containing the checksummed reducer and this script}
shift
(( $# > 0 ))
source_root=/iopsstor/scratch/cscs/$USER/chonk-v02-masked
campaign=${CHONK_ARCHIVE_CAMPAIGN:-chonk-v02-live-20261129}
[[ $campaign =~ ^chonk-v02-[a-z0-9-]+$ ]]
archive=/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/$campaign
mkdir -p "$archive"
chmod 0700 "$archive"
cd "$source_root"
for pair in "$@"; do
    id=${pair%:*}
    mode=${pair#*:}
    [[ $id =~ ^[0-9]+$ ]]
    case "$mode" in
        baseline|replay|runner-control|raw-only) ;;
        *) exit 2 ;;
    esac
    destination="$archive/job-$id"
    if [[ -d $destination ]]; then
        (cd "$destination" && sha256sum -c --status SHA256SUMS)
        continue
    fi
    stage=$(mktemp -d "$archive/.job-${id}.XXXXXXXX")
    chmod 0700 "$stage"
    sacct -X -nP -j "$id" -o JobID,JobName%65,State,ElapsedRaw,AllocTRES%100,NodeList,Start,End > "$stage/sacct.psv"
    state=$(awk -F'|' -v id="$id" '$1 == id {print $3}' "$stage/sacct.psv")
    case "$state" in
        COMPLETED|FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED) ;;
        *) echo "Job $id state $state is not terminal" >&2; exit 1 ;;
    esac
    inputs=()
    if [[ -d run-$id ]]; then inputs+=("run-$id"); fi
    if [[ -f paired-$id.log ]]; then inputs+=("paired-$id.log"); fi
    if (( ${#inputs[@]} )); then
        find "${inputs[@]}" -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum > "$stage/raw-files.sha256"
        tar cf - -- "${inputs[@]}" | gzip -1 > "$stage/raw.tar.gz"
        gzip -t "$stage/raw.tar.gz"
    fi
    if [[ -s run-$id/plain-reference.sha256 ]]; then
        reference=$(cat "run-$id/plain-reference.txt")
        [[ $reference == "$source_root"/run-*/plain-smoke/greedy ]]
        sha256sum -c --status "run-$id/plain-reference.sha256"
        tar -C "$reference" -czf "$stage/referenced-plain.tar.gz" capture.json repeat-0.json repeat-1.json
        gzip -t "$stage/referenced-plain.tar.gz"
    fi
    cp "$work/archive_live.sbatch" "$stage/"
    if [[ $mode != raw-only ]]; then
        cp "$work/reduce_live.py" "$stage/"
        /usr/bin/python3 "$stage/reduce_live.py" "$source_root/run-$id" "$stage/results.json" --mode "$mode"
    fi
    printf 'mode=%s\njob=%s\narchive_job=%s\nreducer_git=%s\n' "$mode" "$id" "$SLURM_JOB_ID" "${work##*/}" > "$stage/source.txt"
    (cd "$stage"; find . -maxdepth 1 -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$stage.manifest"
    mv -- "$stage.manifest" "$stage/SHA256SUMS"
    (cd "$stage" && sha256sum -c --status SHA256SUMS)
    mv -nT -- "$stage" "$destination"
    (cd "$destination" && sha256sum -c --status SHA256SUMS && sha256sum SHA256SUMS)
    echo "Archived $id"
done
