# Does expert-rank load distinguish equally useful speculative prefixes?

Doubleword released per-request draft probabilities, natural target routes for verified proposals, observed acceptance and membership in each recorded verification block. Use DeepSeek-V4-Flash MTP on SPEED-Bench coding and math, and Qwen3.6-35B-A3B DFlash on HumanEval. Pin the Apache-2.0 dataset at `fafa8dc5cd0bd80c8d6ed91f4f84a48255694a8b`. This complements the two autoregressive GLM traces with proposals that can actually be rejected. The DeepSeek source describes an EP2 deployment with attention data parallelism. Its recorded blocks can represent only the reporting rank's local requests. The files lack measured per-step rank timings, dispatch traffic and the expert-to-rank map. [Dataset and schema](https://huggingface.co/datasets/Doubleword/specdec-calibration/tree/fafa8dc5cd0bd80c8d6ed91f4f84a48255694a8b)

## Frozen comparison

- Validate joins across the routing metadata, accept counts and confidence, using model, speculator, config, category, prompt, turn and round. Every recorded lookup must have the expected block width, contiguous slot and request indices, exactly one anchor, aligned accept mask and valid distinct expert IDs within each routed layer. Report invalid routing observations and exclude affected cohorts from cost comparisons. Document any systematic recording issues.
- Keep the original concurrent request grouping. Include blocks with at least two distinct requests with a preceding verified anchor for each request. Within each slice retain up to 1,500 eligible blocks in a deterministic pseudorandom order fixed by the hash of slice name and original block index. This evaluates one decision on the recorded full-length history. Applying shorter widths recursively could change future trajectories.
- Give each policy half the available verification slots, including one mandatory anchor per request. The confidence baseline ranks all draft prefixes by the cumulative product of the recorded token probabilities with stable ties, as in the fixed-budget D-cut comparator. Use all feasible reallocations of exactly one slot or one quarter of the full width from one request to another while leaving the other requests' widths fixed. Include the baseline. These alternatives bound this local change only.
- For each allocation report committed tokens (one anchor plus retained accepted drafts), summed distinct experts across layers and the sum across layers of the busiest rank's assignments. Use contiguous and round-robin mappings of 256 experts onto two ranks, as alternative assumed placements. Each routed expert selection counts as one assignment. These counts omit communication latency, expert replication, kernel efficiency, shared experts and unobserved ranks' batches.
- The causal policy uses each request's **preceding** anchor routes to estimate its rank counts at each candidate width. Restrict candidates to at least 99% of baseline predicted progress including anchors, choose minimum predicted busiest-rank count, and retain the confidence baseline on ties. Report its actual committed tokens and actual rank-load proxy against confidence on all sampled blocks. Current target routes and observed acceptance are unavailable to this policy.
- For a hindsight bound in this candidate set, choose the minimum actual rank load subject to exactly matching the confidence baseline's realized committed tokens and matching its distinct-expert footprint to within 0.5%. Count cohorts with any alternative meeting both controls. If this bound removes less than 5% of the count proxy, stop this local rule at replay. A larger gap is a lead for timing instrumentation, with the predicted and observed gains reported separately. A count saving cannot establish a throughput gain.

Freeze this protocol before inspecting measured route arrays or computing policy outcomes. The public capture schemas and per-run dimensions informed the choices of slices and fixed budgets.

## Reproduce

Download the six files per slice listed in [the pinned input manifest](inputs.json), keeping their dataset directory structure. The open Hugging Face CLI accepts one or more file paths in a single download. Run the following from the repository root with an empty output path.

```bash
analysis=experiments/moe-rank-traces/verified
mapfile -t files < <(jq -r '.slices[] | .path as $prefix | .sha256 | keys[] | $prefix + "/" + .' "$analysis/inputs.json")
hf download Doubleword/specdec-calibration "${files[@]}" --repo-type dataset \
  --revision fafa8dc5cd0bd80c8d6ed91f4f84a48255694a8b --local-dir /tmp/moe-verified-input
uv run --no-project --with numpy==2.5.5 --with pyarrow==26.0.1 python \
  "$analysis/replay.py" /tmp/moe-verified-input /tmp/moe-verified-output
```

## Exploratory analysis of acceptance headroom

The routing comparison above held acceptance and footprint fixed. After completing it, we added an acceptance-only analysis on the same recorded blocks to ask how much a better predictor could gain. This is a secondary analysis specified after viewing the rank-count results, before calculating the acceptance bounds or fitting the calibration below.

1. On each of the originally selected 1,500 blocks, compare uniform, draft-probability ranking, and an exact hindsight allocation that may redistribute all slots. Commit one anchor per request and as many accepted drafts as fit the shared budget. Pool committed tokens over blocks, with the full-width outcome as a reference.
2. To test a feasible predictor, split the prompts at the midpoint of their sorted IDs within each source. Fit on all full-width rounds of the first half. Keep only original sampled blocks composed entirely of second-half prompts for evaluation, retaining all original peers and reporting the remaining coverage. Use the cumulative product of per-token probabilities as the predictor input. At each depth, estimate prefix survival in ten training-set quantile bins, shrinking each bin towards the depth's training mean with 16 pseudocounts. Coalesce tied boundaries and take the cumulative minimum across depths before ranking. Fit once, with no workload or holdout tuning.
3. Report the baseline, calibrated and hindsight committed tokens on the identical held-out blocks. This tests a portable confidence-only baseline on the available MoE recordings. The DScale network additionally uses hidden-state and logit projections, which these sources do not expose. This exploratory comparison supplies neither live step time nor the value of conditioning on unobserved target routing.

Run `headroom.py INPUT_ROOT PUBLISHED_BLOCK_TABLES NEW_JSON` in the same NumPy and PyArrow environment as the replay. It revalidates the source digests, recorded block IDs, budgets and confidence baseline counts before computing the secondary comparison. The published block tables are in `results/moe-rank-traces/verified-dec04`.
