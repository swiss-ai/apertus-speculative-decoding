#!/bin/bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=1 --time=00:12:00 --job-name=chonk-box-check
set -euo pipefail
umask 077
: "${SCORE_DIR:?source and wheels}" "${SCORE_SHA:?commit}"
[[ $# -gt 0 ]]
root=/iopsstor/scratch/cscs/$USER/chonk-v02-masked
parent=/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/chonk-v02-answer-check-20261129
out="$parent/job-$SLURM_JOB_ID"
mkdir -p "$parent"
mkdir "$out"
cp "$SCORE_DIR"/{score.py,score_cells.sbatch,SHA256SUMS} "$out/"
(cd "$SCORE_DIR" && sha256sum -c SHA256SUMS) > "$out/input-checks.txt"
arch=$(uname -m)
wheel=$(find "$SCORE_DIR" -maxdepth 1 -name "tokenizers*manylinux2014_${arch}.whl")
test -f "$wheel"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
/usr/bin/python3.11 -m zipfile -e "$wheel" "$tmp"
export PYTHONPATH="$tmp" TOKENIZERS_PARALLELISM=false
tokenizer="$root/checkpoints/chonk-lc-16k-v0.2-iter_0018315/tokenizer.json"
printf 'commit=%s\njob=%s\nnode=%s\n' "$SCORE_SHA" "$SLURM_JOB_ID" "$(hostname)" > "$out/deployment.txt"
for id in "$@"; do
    [[ "$id" =~ ^[0-9]+$ ]]
    run="$root/run-$id"
    test -s "$run/prompts.json"
    mkdir "$out/$id"
    shopt -s nullglob
    count=0
    for summary in "$run"/*/[123]-{on,off}/summary.json "$run"/*/round-[024]-on/summary.json; do
        cell=${summary%/summary.json}
        arm_dir=${cell%/*}
        suffix=${cell##*/}
        name=${arm_dir##*/}-$suffix
        expected=6
        if [[ $suffix =~ ^round-([024])-on$ ]]; then expected=${BASH_REMATCH[1]}; fi
        /usr/bin/python3.11 "$SCORE_DIR/score.py" cell "$cell" "$run/prompts.json" "$tokenizer" "$out/$id/$name.json" --round "$expected"
        count=$((count+1))
    done
    printf '%s %d\n' "$id" "$count" >> "$out/scored.txt"
    (( count > 0 )) || exit 1
done
(cd "$out" && find . -type f ! -name SHA256REPORT -print0 | sort -z | xargs -0 sha256sum > SHA256REPORT)
