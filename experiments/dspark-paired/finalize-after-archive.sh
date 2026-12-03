#!/usr/bin/env bash
# Generate the combined decisions and figure once both campaign archives are complete.
set -euo pipefail
umask 077

eight_control=${1:?8B recovery controller directory}
seventy_campaign=${2:?70B campaign root}
seventy_archive=${3:?70B shareable archive directory}
out=${4:?combined output directory}
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
python=${PAIRED_ANALYSIS_PYTHON:-python3}
eight_ready="$(dirname -- "$eight_control")/shareable-archive.txt"
seventy_ready="$seventy_archive/archive-sha256.json"
parent=$(dirname -- "$out")
mkdir -p -- "$parent"
exec 9>"$out.lock"
flock -n 9 || { echo 'Another finalizer owns this output.' >&2; exit 1; }
if [[ -e "$out" ]]; then
    (cd "$out" && sha256sum --check --strict SHA256SUMS)
    exit
fi
echo "Waiting for $eight_ready and $seventy_ready"
while [[ ! -s "$eight_ready" || ! -s "$seventy_ready" ]]; do sleep 60; done

shopt -s nullglob
gates8=("$eight_control"/confirm/block-*-part-*/correctness.json)
gates70=("$seventy_campaign"/confirm/block-*/partition-*/correctness.json)
(( ${#gates8[@]} > 0 && ${#gates70[@]} > 0 )) || { echo 'Missing correctness reports.' >&2; exit 1; }
eight_report="$eight_control/report.json"
seventy_report="$seventy_campaign/confirmation-report.json"
work=$(mktemp -d -- "$parent/.combined-report-XXXXXXXX")
revision=$(if [[ -f "$repo/REVISION" ]]; then cat "$repo/REVISION"; else git -C "$repo" rev-parse HEAD; fi)
command=("$python" -m apertus_bench.dspark_paired_decision
    --report-8b "$eight_report" --gates-8b "${gates8[@]}"
    --report-70b "$seventy_report" --gates-70b "${gates70[@]}" --out "$work/result")
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
echo "Generating combined report at $work/result"
"${command[@]}"
(
    cd "$work/result"
    sha256sum -- "$eight_report" "$seventy_report" "${gates8[@]}" "${gates70[@]}" \
        "$eight_ready" "$seventy_ready" > input-sha256.txt
    {
        printf 'source revision %s\n' "$revision"
        "$python" -c 'import sys, matplotlib; print(sys.executable, sys.version, "matplotlib", matplotlib.__version__)'
        printf '%q ' "${command[@]}"
        printf '\n'
    } > provenance.txt
    sha256sum -- decisions.json dspark-paired-speedup.png provenance.txt input-sha256.txt > SHA256SUMS
)
mv -T -- "$work/result" "$out"
rmdir -- "$work"
echo "Combined report archived at $out"
