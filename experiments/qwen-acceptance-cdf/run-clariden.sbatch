#!/usr/bin/env bash
#SBATCH --job-name=qwen4b-acceptance-cdf
#SBATCH --account=infra01
#SBATCH --partition=xfer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:04:00
set -euo pipefail
source_dir=$1
trace_archive=$2
capture_archive=$3
output_dir=$4
mkdir "$output_dir"
cd "$source_dir"
export PYTHONPATH="$PWD/methods/tree"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
root=results/qwen3-4b
checked="$PWD/$root/workload-shape/full-20261127-4052179/cluster-only-sha256.txt"
native_checked="$PWD/$root/feedback-pilot/4107305/derived-sha256.txt"
{
    echo "job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST"
    cat SOURCE_REVISION
    python3 -c 'import numpy, scipy, sys; print(sys.version); print(numpy.__version__, scipy.__version__)'
    (cd "$trace_archive" && sha256sum --check "$checked")
    (cd "$capture_archive" && sha256sum --check "$native_checked")
    cmp "$capture_archive/comparison.json" "$root/feedback-pilot/4107305/comparison.json"
} > "$output_dir/provenance.txt"
specs=experiments/qwen-acceptance-cdf
python3 "$specs/cdf.py" --aggregate "$root/workload-shape/full-20261127-4052179/aggregate.json" \
    --output "$output_dir/replay-cells.json" replay --shape "$trace_archive/shape" \
    --captures "$trace_archive/captures" --target-contract targets/qwen3-4b/contract.json
python3 "$specs/predict.py" --native "$capture_archive" --captures "$trace_archive/captures" \
    --target-contract targets/qwen3-4b/contract.json --output "$output_dir/prediction.json"
(cd "$output_dir" && sha256sum replay-cells.json prediction.json > derived-sha256.txt)
