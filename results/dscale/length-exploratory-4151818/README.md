# Qwen3 accepted-length prediction and verification budgets — exploratory replay

Draft confidence predicted the exact number of accepted draft tokens on **23.4% of 4B steps and 25.1% of 8B steps**. Adding prefix statistics improved mean absolute error and depth-probability error for both neural architectures on both targets. A GRU with those statistics got the exact count on **22.3% and 22.2%** of steps. Its eight-slot committed-token differences from D-cut were **−1.16%** on 4B (paired 95% interval −2.43% to +0.19%) and **−0.59%** on 8B (−1.95% to +0.61%). An advantage over D-cut is inconclusive on these prompts. [Paired comparisons and workload breakdown](measurements.md)

| Target | Development choice | Exact accuracy on archive holdout | Gain over D-cut at eight slots | Smallest holdout budget matching D-cut at eight | Budget frozen on development |
|---|---|---:|---:|---:|---:|
| Qwen3-4B | D-cut confidence | 23.4% | 0% (same policy) | 8 | 8 |
| Qwen3-8B | Calibrated confidence | 20.4% | +0.13% [−0.10%, +0.36%] | 8 | 9 |

![Exact accepted-length accuracy by target and workload](exploratory-prediction.png)

The original checkpoints, prompt split, 1,212 and 1,323 request-steps, and all published integer policy counts reproduced. Within each target, four-fold development validation selected the method with the lowest mean squared error for the probability of reaching each draft depth. On 8B, calibration improved held-out depth-probability error from 0.0810 to 0.0780 while lowering exact-count accuracy from 25.1% to 20.4%. The depth-specific means and their prompt-bootstrap intervals are available for all methods and individual seeds. [Archive reproduction](../length-replay-20261210/README.md) · [Depth calibration CSV](depth-calibration.csv) · [Folds and seed results](../predictor-exploratory-4151794/README.md)

![Accepted drafts retained by verification budget](exploratory-retention.png)

On 8B the selected calibration kept **6,630 accepted drafts**, ten more than D-cut at eight slots. On reference-stable steps the gain was +0.03% [−0.18%, +0.23%]. Omitting one held-out prompt at a time and rebuilding the pooled batches gave gains from −0.03% to +0.20%. With its development-selected budget of nine, calibration increased progress by 4.82% [4.19%, 5.49%] over eight-slot D-cut while spending 12.5% more verification slots per active request. These are single-step comparisons along recorded full-width trajectories. Serving throughput depends on executed shapes, timing and future request trajectories. [Detailed 4B results](4b.json) · [Detailed 8B results](8b.json)

## Reproducibility and compute

Each target had 16 fit and 16 held-out prompts per workload. Neural fits used the same loss, 20 epochs and three seeds. The common allocator ranks prefix reach scores within each live batch. The original DScale adjustment is also shown. Width one retained zero drafts and width 16 retained all accepted drafts for every evaluated policy. Every budget conserved slots, the exact oracle matched exhaustive synthetic allocations, and every archived eight-slot policy count matched in both workloads and both slices. Uncertainty uses 2,000 prompt-paired resamples within workload, conditional on the observed cohorts. The leave-one-out check rebuilds cohorts and live counts. [Frozen protocol](../../../experiments/dscale/length-study.md)

The new replay, predictor fitting (including one failed startup), budget freeze and evaluation used **1,664 allocated CPU-seconds (0.462 CPU-hours) and zero GPU-hours**. The original capture used 1.316 allocated MI250X compute-die-hours, including its failed launch. Fresh prompt preparation and serving runs have separate accounting. [Reproduction records](../length-replay-20261210/) · [Predictor accounting](../predictor-exploratory-4151794/) · [Freeze accounting](freeze-accounting.psv) · [Evaluation accounting](accounting.psv)

Evaluation ran at Git revision `2583b220648f79ce627dbdc8a0a494cbba6738ce`. The protected archive root is `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/dscale-length-report`. It stores verified source, batch scripts, package versions, cohort totals and task-specific inputs or input references. Freeze job `4151817` has manifest SHA256 `09e15313d5c6077da1055679a1ddbbfaf5b0b946d5bd2bd3f3eb028d8067c28a`. Evaluation job `4151818` has manifest SHA256 `7f3d7dd80086af0c5bd1d282cf66bd9a1520ccf81d84f93d1fefd4c07109d60c`. Render the figures with `python experiments/dscale/plot_length.py Exploratory results/dscale/length-exploratory-4151818 NEW_DIRECTORY`. [Development freeze](development-freeze.json) · [Freeze command](freeze-command.txt) · [Evaluation command](submit-command.txt) · [Archive manifest](archive-files.sha256)
