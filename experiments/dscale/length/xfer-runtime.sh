# Source from xfer batch jobs after setting the protected output directory (out).
# Install the checksum-pinned CPU runtime in a job-private temporary directory.
old_scratch=/iopsstor/scratch/cscs/faruk_zahiragic/dscale-reproduction-dec04
runtime=/iopsstor/scratch/cscs/faruk_zahiragic/chonk-v02-claim-scores/runtime-494c2be7/runtime.tgz
printf '%s  %s\n' 6eed27ff7086906626c81aa7cf374c1ff1198808f5ddb9d05b358067033ea4a7 "$runtime" \
    ec831939765474162efb6c8c813e2b10908b26b04eaf98ac3e2972fa12d189b9 "$old_scratch/uv-x86" \
    | tee "$out/runtime.sha256" | sha256sum -c -
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
tar xzf "$runtime" -C "$tmp"
python_bin="$tmp/cpython-3.13.15-linux-x86_64-gnu/bin/python3.13"
export UV_CACHE_DIR="$old_scratch/uv-cache-x86"
export PYTHONPATH="$tmp/libs"
wheel='https://download-r2.pytorch.org/whl/cpu/torch-2.11.0%2Bcpu-cp313-cp313-manylinux_2_28_x86_64.whl#sha256=45025d7752dbc6b4c784c03afaee9c5f19730ce084b2e43fc9a2fe1677d9ff86'
"$old_scratch/uv-x86" pip install --offline --python "$python_bin" --target "$tmp/libs" \
    --only-binary=:all: "$wheel" numpy==2.3.5
"$old_scratch/uv-x86" pip freeze --python "$python_bin" --path "$tmp/libs" > "$out/packages.txt"
"$python_bin" -c 'import sys, numpy, torch; print(sys.version, numpy.__version__, torch.__version__); print(torch.__config__.show())' > "$out/runtime.txt"
