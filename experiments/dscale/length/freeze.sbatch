#!/usr/bin/env bash
#SBATCH --account=infra01 --partition=xfer --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=6G --time=00:15:00 --job-name=dscale-length-freeze
set -euo pipefail
umask 027
source=$1
out=$2
gsm8k=$3
humaneval=$4
archive=/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/dscale-reproduction-dec04
cd "$source"
old_scratch=/iopsstor/scratch/cscs/faruk_zahiragic/dscale-reproduction-dec04
runtime=/iopsstor/scratch/cscs/faruk_zahiragic/chonk-v02-claim-scores/runtime-494c2be7/runtime.tgz
printf '%s  %s\n' 6eed27ff7086906626c81aa7cf374c1ff1198808f5ddb9d05b358067033ea4a7 "$runtime" \
    ec831939765474162efb6c8c813e2b10908b26b04eaf98ac3e2972fa12d189b9 "$old_scratch/uv-x86" \
    | sha256sum -c -
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
tar xzf "$runtime" -C "$tmp"
py="$tmp/cpython-3.13.15-linux-x86_64-gnu/bin/python3.13"
export UV_CACHE_DIR="$old_scratch/uv-cache-x86"
export PYTHONPATH="$tmp/libs:$PWD/methods/eagle:$PWD/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$old_scratch/uv-x86" pip install --offline --python "$py" --target "$tmp/libs" --only-binary=:all: \
    transformers==4.57.3 huggingface-hub==0.36.0 tokenizers==0.22.1 jinja2==3.1.6
"$py" experiments/dscale/length/freeze_prompts.py \
    --archive "$archive" --gsm8k "$gsm8k" --humaneval "$humaneval" --output "$out"
cp SOURCE_REVISION "$out/"
"$old_scratch/uv-x86" pip freeze --python "$py" --path "$tmp/libs" > "$out/packages.txt"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
(cd "$out" && sha256sum manifest.json source-eligibility.jsonl */*/*.jsonl > inputs.sha256)
