# What accepted-length prediction buys Qwen3 DFlash

**Keep draft-confidence ranking as the scheduling baseline.** The extra inputs improved prediction error, and the recurrent model reduced the size of a miss. Neither result gave the development-selected predictor a measurable advantage at the same verification budget. Packed DFlash diverged from plain greedy generation before EOS on both engine builds, so neither target qualified for an end-to-end serving trial.

## Yu’s two questions

| Fresh confirmation, pooled | Qwen3-4B | Qwen3-8B |
|---|---:|---:|
| Request-steps (96 prompts per target) | 4,687 | 4,799 |
| Plain confidence, exact length / mean absolute error | 24.3% / 1.81 tokens | 24.1% / 1.86 tokens |
| GRU + added statistics, exact length / mean absolute error | 25.2% / 1.82 tokens | 25.6% / 1.76 tokens |
| Development-selected predictor | D-cut confidence | Calibrated confidence |
| Selected predictor, exact length / mean absolute error | 24.3% / 1.81 tokens | 21.3% / 1.85 tokens |
| Selected predictor vs. D-cut, committed progress at eight slots | 0% (identical policy) | +0.02% [−0.08%, +0.11%] |
| Smallest observed budget matching D-cut at eight | 8 | 8 |

1. **Predicting accepted length.** Adding running draft confidence, entropy and generation offset to the MLP improved exact accuracy by 2.2 percentage points on 4B and 1.4 on 8B. With these features, replacing the MLP with the GRU reduced mean absolute error by 0.16 and 0.15 tokens. It had an inconclusive effect on exact accuracy. The fit-only 8B calibration predicted a 27.8% chance of reaching the eighth draft against 28.3% observed. Plain confidence predicted 22.8%. [Confirmation prediction figure](../length-confirmation-799779/confirmation-prediction.png) · [Paired architecture and feature comparisons](../length-confirmation-799779/measurements.md) · [Depth calibration](../length-confirmation-799779/depth-calibration.csv)

2. **Scheduling at equal budget.** At eight slots the selected 8B calibration kept 23,586 accepted drafts and D-cut kept 23,580. Even the hindsight allocator could add only 4.55% progress at this same budget on these 8B steps. The frozen 8B progress-matching width of nine delivered 3.88% more committed tokens per step [3.55%, 4.24%] and required 12.5% more slots. On reference-stable steps the equal-budget difference was 0.00% [−0.08%, +0.08%]. The earlier exploratory 8B estimate of +0.13% also spanned zero. [Confirmation retention figure](../length-confirmation-799779/confirmation-retention.png) · [Fresh report](../length-confirmation-799779/README.md) · [Separate exploratory report and figures](../length-exploratory-4151818/README.md)

The comparison used 48 previously unseen GSM8K prompts and 48 HumanEval prompts on both models. Selection used four prompt-disjoint folds on development. Rates pool all eligible steps. Intervals resample whole prompts within workload, conditional on observed batches. Rebuilding batches after omitting one prompt at a time gave an 8B equal-budget gain of −0.03% to +0.05%. [Frozen protocol](../../../experiments/dscale/length-study.md) · [Split, eligibility and original replay](../length-replay-20261210/README.md) · [Fit records](../predictor-independent-4152382/README.md) · [Progress budget freeze](../length-development-4152383/README.md)

## Can the engine turn these decisions into useful tokens per second?

At concurrency eight, reducing the average verifier width from 16 to eight to one reduced actual target-forward positions from 128 to 64 to eight. DFlash still proposed 15 tokens per active request. The plain greedy target and ragged-width-eight arm agreed on 6/8 (4B) and 4/8 (8B) prompts on Beverin MI300A. They agreed on 6/8 and 7/8 on Clariden GH200. Every reported disagreement began before EOS. These are eight-prompt compatibility probes on the pinned heads and engine builds. [MI300A 4B](../length-serving/beverin-799358-4b/README.md) · [MI300A 8B](../length-serving/beverin-799358/README.md) · [GH200 both targets](../length-serving/clariden-4153023/README.md)

The dedicated MI300A profile measured 2,560 natural-stop cells across 1–8 active requests, widths 1–16, both workloads and two passes. It used the frozen controller for each target and measured feature extraction, prediction, allocation, packing, proposal, verification and total step time. At concurrency eight, halving the verifier work from width 16 to eight saved 0.59–0.69 ms per 4B step and 1.07–1.38 ms per 8B step. DFlash still ran a full draft proposal. Phase timers include synchronization and some phases overlap. The following values are medians of the two pass medians, in milliseconds per engine step.

| Target and controller | Workload | Width 1 | Width 8 | Width 16 |
|---|---|---:|---:|---:|
| 4B D-cut | GSM8K | 25.71 | 30.33 | 31.01 |
| 4B D-cut | HumanEval | 25.59 | 30.50 | 31.09 |
| 8B calibrated | GSM8K | 27.35 | 32.40 | 33.47 |
| 8B calibrated | HumanEval | 27.14 | 32.04 | 33.43 |

Throughput tuning and the earlier progress-matching rule answer different questions. With measured cost, development selected width 16 for the candidate and fixed baseline on both models. Adaptive D-cut could choose widths 4, 8, 12 or 16 for each cohort based on its predicted progress and measured time. The timing analyst received confirmation inputs after the development settings and their input checksums were sealed. The candidate and its progress-matching width had been frozen separately before the fresh predictions were scored.

| Confirmation slice | Candidate | Runtime-tuned D-cut | Best fixed width | Candidate vs. tuned D-cut | Candidate vs. fixed |
|---|---:|---:|---:|---:|---:|
| 4B, all | 1,513.89 | 1,522.53 | 1,573.99 | −0.57% | −3.82% |
| 4B, stable | 1,519.50 | 1,532.27 | 1,578.84 | −0.83% | −3.76% |
| 8B, all | 1,402.58 | 1,408.92 | 1,459.07 | −0.45% | −3.87% |
| 8B, stable | 1,425.47 | 1,430.84 | 1,482.79 | −0.38% | −3.87% |

Units are **projected committed tokens per second before replay correction**. The numerator counts anchors and accepted drafts along recorded trajectories. The denominator sums measured step times for the matching workload, active count, width and controller. These diagnostic rates cannot establish useful output throughput. A correction requires matching live greedy tokens and termination on the development control. Among the distinct timing cells used by the candidate, 13 lacked a valid correction on 4B, and 11 on 8B over all confirmation steps. The stable subset still lacked 13 and 10, respectively. Both baselines also had missing factors. The corrected gain is consequently undefined on both targets. The greater-than-5% criterion could not be established, and the greedy-correctness requirement independently failed. Neither model advanced to repeated deployment trials, so useful output tokens/s, end-to-end p95 latency and across-deployment variation remain unmeasured. [Timing, controller costs and gate receipts](../length-serving/beverin-799761/README.md) · [Earlier forced-horizon controls](../length-serving/beverin-799436/README.md)

## Compute and reproducibility

| Stage | Allocated GPU-hours |
|---|---:|
| Original capture, historical and separate | 1.316 MI250X compute-die-hours |
| Reproduce, split, fit predictors and freeze progress budgets | 0 |
| Fresh reference and trace capture, including retries and shared-device probes | 14.793 MI300A |
| Standalone MI300A probe and first control profile | 2.303 MI300A |
| Dedicated natural-stop profile and development timing lock | 3.043 MI300A |
| CPU-only confirmation statistics on an allocated GPU node | 0.172 MI300A |
| GH200 compatibility check and failed launch | 1.024 GH200 |
| **New study total** | **20.312 MI300A + 1.024 GH200 = 21.337 GPU-hours** |

The new study used 1,049.92 allocated CPU-hours, including whole GPU-node CPU allocations. Accounting covers 27 Slurm jobs across both sites. Thirteen completed, six exited with failure, one timed out and seven were canceled. Six of the canceled jobs received zero allocation. The successful fresh capture verified and reused 103 traces from the timeout. The dedicated timing run completed all 2,560 measurements before its host Python failed during finalization. The follow-up verified the raw cells and rebuilt the summary under the pinned CPU runtime. The final confirmation diagnostic used a checksum-verified local copy while its duplicate Slurm reservation was still pending. The table counts shared capture/probe job 799358 once. Per-stage rounding can change the final decimal. [Allocation ledger](slurm-accounting.psv) · [Capture provenance](../length-replay-20261210/provenance.json) · [Timing archives and source revisions](../length-serving/beverin-799761/README.md)

The integration branch starts at `b9c99be33` with separate data, predictor and timing worktrees. Original held Clariden job 4107479 and its pending dependents 4107913, 4108146 and 4110360 retained their original states. The protected archives contain input manifests and hashes, exact commands, model revisions, software, raw measurements and job records. The linked GitHub results provide the numerical summaries, figures, code and reproducibility receipts. [Original replay and pinned records](../length-replay-20261210/README.md) · [Fresh confirmation archive](../length-confirmation-799779/README.md) · [Development selections](../length-development-4152383/README.md)
