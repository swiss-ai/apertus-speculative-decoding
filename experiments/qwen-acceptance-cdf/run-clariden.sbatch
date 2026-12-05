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
python_archive=$5
package_archive=$6
package_sha256=$7
runtime_dir=$(mktemp -d)
trap 'rm -rf -- "$runtime_dir"' EXIT
mkdir "$output_dir"
cd "$source_dir"
runtime_sha256=6eed27ff7086906626c81aa7cf374c1ff1198808f5ddb9d05b358067033ea4a7
printf '%s  %s\n' "$runtime_sha256" "$python_archive" "$package_sha256" "$package_archive" \
    | sha256sum --check
tar -xzf "$python_archive" -C "$runtime_dir"
tar -xzf "$package_archive" -C "$runtime_dir"
python="$runtime_dir/cpython-3.13.15-linux-x86_64-gnu/bin/python3.13"
export PYTHONPATH="$runtime_dir/libs:$PWD/methods/tree"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
root=results/qwen3-4b
checked="$PWD/$root/workload-shape/full-20261127-4052179/cluster-only-sha256.txt"
native_checked="$PWD/$root/feedback-pilot/4107305/derived-sha256.txt"
{
    echo "job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST"
    cat SOURCE_REVISION
    echo "python_archive_sha256=$runtime_sha256 package_archive_sha256=$package_sha256"
    "$python" -c 'import numpy, scipy, sys, yaml; print(sys.version); print(numpy.__version__, scipy.__version__, yaml.__version__)'
    (cd "$trace_archive" && sha256sum --check "$checked")
    (cd "$capture_archive" && sha256sum --check "$native_checked")
    cmp "$capture_archive/comparison.json" "$root/feedback-pilot/4107305/comparison.json"
} > "$output_dir/provenance.txt"
specs=experiments/qwen-acceptance-cdf
"$python" "$specs/cdf.py" --aggregate "$root/workload-shape/full-20261127-4052179/aggregate.json" \
    --output "$output_dir/replay-cells.json" replay --shape "$trace_archive/shape" \
    --captures "$trace_archive/captures" --target-contract targets/qwen3-4b/contract.json
"$python" "$specs/predict.py" --native "$capture_archive" --captures "$trace_archive/captures" \
    --target-contract targets/qwen3-4b/contract.json --output "$output_dir/prediction.json"
(cd "$output_dir" && sha256sum replay-cells.json prediction.json > derived-sha256.txt)
