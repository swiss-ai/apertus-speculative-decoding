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
eight_archive=$(<"$eight_ready")
eight_manifest="$eight_archive/SHAREABLE-SHA256SUMS"
eight_attempts="$eight_control/confirm/selected-attempts.json"
"$python" - "$eight_control" "$eight_manifest" "$eight_attempts" \
    "$seventy_campaign" "$seventy_ready" "${gates8[@]}" -- "${gates70[@]}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

control, eight_manifest, attempts, seventy, seventy_manifest = map(Path, sys.argv[1:6])
separator = sys.argv.index("--", 6)
eight_gates = list(map(Path, sys.argv[6:separator]))
seventy_gates = list(map(Path, sys.argv[separator + 1:]))
eight_hashes = {path: digest for digest, path in (
    line.split("  ", 1) for line in eight_manifest.read_text().splitlines()
)}
selected = json.loads(attempts.read_text())
seventy_hashes = json.loads(seventy_manifest.read_text())

def verify(source, expected):
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Confirmation input checksum differs from its archive: {source}")

verify(control / "report.json", eight_hashes[f"{control.name}/report.json"])
for gate in eight_gates:
    raw = Path(selected[gate.parent.name]["path"]) / gate.name
    verify(gate, eight_hashes[str(raw.relative_to(control.parent))])
for source in (seventy / "confirmation-report.json", *seventy_gates):
    verify(source, seventy_hashes[f"campaign/{source.relative_to(seventy)}"])
PY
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
        "$eight_ready" "$eight_manifest" "$eight_attempts" "$seventy_ready" > input-sha256.txt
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
