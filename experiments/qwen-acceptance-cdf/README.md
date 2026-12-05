# Qwen3-4B accepted draft counts and predictability

## Exploratory protocol

Estimate the step-weighted distribution of accepted draft tokens A (excluding
the anchor and any verifier token) separately by workload at k=3, 5 and 7.
Use the existing Red Hat DSpark shape gate for directly served k=3 and k=7 in
both greedy and temperature-one decoding. Reconstruct integer histograms from
before/after counter deltas and require full-width proposals and conservation
of the draft-step and accepted-token counts. Compute min(A7, 5) separately on
the same k=7 serving steps. For all three budgets, walk the archived greedy
target traces at the chosen k, using only the consecutive matching draft
prefix. Verify exact agreement with the archived replay histograms. Keep
capture-limited near-end counts and finish causes visible in the outputs.
There is no live k=5 arm in the source study.

Use the original 4107305 split of 16 fit and 16 test prompts in each of chat
and multilingual code. Check the input prompt hashes are disjoint. Prespecify
native DSpark conditional acceptance logits, pooled and workload-specific
empirical fit priors, and per-depth logistic calibration of the native logits
using the fit-only fixed-k=7 replay. For the count comparison, score every
model on the same full-width visited anchors for each fixed-k test replay,
using posterior medians for MAE, modes for exact accuracy, and survival
probabilities for ranked probability score and reliability. Use benchmark
workload labels only for the offline workload prior. Full-width eligibility
is an offline labeling check. Calibration uses the reachable, observable
prefix and its first rejection, where available. Leave the scores of
unreached positions out of the conditional fit.

For the verifier decision, compare uniform, native and calibrated policies
at the same mean draft-slot budget per active request in the archived mixed
queue at C=16 and budgets 3 and 5. Compare against native confidence as the
practical reference. Treat improvements as evidence for further investigation
if they hold on the same test prompts and budget, with counts and
verification efficiency reported separately. Report replay efficiency in
tokens per active request-step, with no latency or throughput inference.

## Reproduce the published files

The [report](../../docs/qwen3-4b-accepted-draft-counts.md) identifies the
Clariden results archive. For the cluster-only replay and confidence
analysis, run `run-clariden.sbatch` against the pinned source and original
captures. The archive includes the exact source bundle, the batch script,
its dependency archive, and the resulting `replay-cells.json` and
`prediction.json`. The cluster result checksums apply to those two files.
The script arguments are the source bundle directory, original greedy study
root, original native capture directory, new output directory, x86 Python
archive, x86 package archive, and SHA-256 of the package archive.

Reconstruct the served counts and render the final tables and figures from
the repository root. Use a fresh output directory and set `replay_cells` to
the verified aggregate replay file from the Clariden archive.

```bash
export PYTHONPATH="$PWD/src:$PWD/methods/tree"
input=results/qwen3-4b/workload-shape
output=$(mktemp -d)
python3 experiments/qwen-acceptance-cdf/cdf.py \
    --aggregate "$input/full-20261127-4052179/aggregate.json" \
    --output "$output/served-cells.json" served \
    --gate "$input/gate-20261127-4052199"
python3 experiments/qwen-acceptance-cdf/render.py \
    --served "$output/served-cells.json" --replay "$replay_cells" \
    --output "$output"
```

The archived served extraction and rendering used Python 3.13.5,
NumPy 2.5.2 and Matplotlib 3.11.1.
