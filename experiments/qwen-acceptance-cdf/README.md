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
