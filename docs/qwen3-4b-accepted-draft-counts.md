# Qwen3-4B accepted draft counts by workload

This study measures the distribution of accepted draft tokens per speculative
step for Qwen3-4B with Red Hat's DSpark drafter. It covers 28 workloads with
32 prompts per workload, for 896 prompts in each serving arm and in the
greedy trace replay. $A$ counts consecutive accepted **draft tokens** and
excludes the anchor and any target token emitted after verification. For
example, $A=0$ means the step contributed no accepted draft tokens.

## Per-workload distributions

![Per-workload empirical CDFs for greedy k=3 and k=7 serving and k=5 replay](../results/qwen3-4b/acceptance-cdf/cdf-greedy.png)

![Per-workload empirical CDFs for temperature-one k=3 and k=7 serving and k=7 steps clipped at five](../results/qwen3-4b/acceptance-cdf/cdf-temperature-1.png)

The [CSV](../results/qwen3-4b/acceptance-cdf/cdf.csv) gives the integer bin
count, cumulative count and CDF for every $a=0,\ldots,k$. The
[JSON](../results/qwen3-4b/acceptance-cdf/cdf.json) includes the same data and
the replay boundary denominators. Each CDF weights draft steps equally
within the workload. Each trial uses the following source definitions.

| Source | k | Denominator and interpretation |
|---|---|---|
| `served` | 3, 7 | Live vLLM draft steps at concurrency 1, separately for greedy and temperature 1. Exact aggregate counts from counter deltas after warmup. |
| `same_k7_steps_clipped` | 5 | The **same** live k=7 steps, with $A$ capped at 5. Counts are exact on those steps because reaching depth 5 is the same event on those proposals. A live k=5 arm can visit different anchors and draft different proposals. |
| `greedy_trace_replay` | 3, 5, 7 | Fixed-k walks over archived plain-vLLM greedy continuations. Each k has its own walk and denominator. The replay uses teacher-forced DSpark match data through the first mismatch, which is the reachable prefix on those captured trajectories. |

The source serving gate ran four arms at temperature 0 or 1, top-p 1 and a
512-token cap. There were 123,102 and 101,787 greedy draft steps at k=3 and
k=7 respectively, and 135,229 and 118,814 temperature-one draft steps.
Every cell had 32 successful requests. All 478,932 measured draft steps
proposed exactly k tokens. The engine counters omit rounds with no draft
attempt and do not identify EOS or cap events per step. The snapshots also
lack a per-step mapping to tokens returned by the API.

For each cell, let $S_0$ be the delta in draft steps and $S_j$ the
delta in accepted tokens at draft position $j$, using one-based positions.
Prefix verification makes $S_j=\#\{A\ge j\}$; $S_{k+1}=0$. The exact bin
count for $A=a$ is $S_a-S_{a+1}$. All 112 served-cell histograms matched
the archived step counts and independently conserved total accepted tokens.

| Greedy k=7 serving | Draft steps | P$A=0$ | P(A=7) |
|---|---:|---:|---:|
| chat | 3,948 | 35.5% | 8.1% |
| code-multi | 2,902 | 14.9% | 24.2% |
| math-gsm8k | 1,414 | 9.8% | 41.9% |
| json-schema | 358 | 0.8% | 74.6% |
| translate-from-en | 2,115 | 46.9% | 0.7% |

The large shifts between chat, code and JSON show why a common accepted-count
prior is coarse. High greedy acceptance on some low-resource language slices
coincides with repetitive target output in the original quality check. For
example, Amharic reached all seven on 57.3% of greedy steps and 8.5% of
temperature-one steps. [Original Qwen3-4B study](workload-distribution-shape-qwen3-4b.md)

### Greedy replay boundaries

The first emitted target token starts each replay. At a visited anchor we
count the longest matching prefix within the next k captured positions and
advance by the accepted prefix and one target position, if available. A
terminal EOS token can count if it was drafted and matched. The final token
itself does not start a draft step because the capture supplies no following
position. The 896 plain-target continuations contain 486 recorded EOS
endings and 410 completions at the request cap.

The replay includes short steps against the available end of the transcript.
The JSON also provides full-width-only counts, short steps grouped by finish
reason, and short steps where every captured draft position matched. Those
last counts mark boundaries beyond which the counter cannot say how a longer
unbounded continuation would have matched. This matters particularly at the
generation cap. After the first rejection, the remainder of the draft block
does not supply individual token labels. The k=5 greedy distribution
describes this replay; temperature-one k=5 uses the fixed-step clipping
calculation in the table above. The experiment's original aggregate
histograms matched the recomputed greedy counts in all 84 workload/budget
cells.

At k=5 the 107,657 replayed steps included 1,109 short steps (609 EOS,
500 cap), or 1.0% of the denominator. The full-width k=5 replay includes
106,548 steps. Of the 500 short cap steps, 250 matched all remaining
captured positions. Exact integer bins for chat at k=5 were
`[1417, 905, 552, 313, 264, 677]` across 4,128 steps.

## Can runtime inputs predict accepted count?

Native DSpark confidence materially improves count prediction on these
greedy chat and code traces. It leaves substantial uncertainty about the exact
count, especially at k=7. At a fixed draft-slot budget, confidence better
ranks where to verify more tokens than uniform allocation in this replay.

The capture contains native DSpark logits computed on the drafter's own
greedy proposal path, without access to target verification outcomes. The
original capture validated all 24,702 replay anchors against archived greedy
prefix lengths with zero disagreements. Prediction uses the source study's
frozen fit and holdout split, each with 16 chat and 16 multilingual-code
prompts. No prompt token hash appears in both splits. The logits would
be available after proposals are computed and before target verification.
The fit uses the native confidence of reached draft positions and their
conditional acceptance labels along fixed-k=7 fit walks. The learned version
applies one logistic intercept and slope per position before multiplying
conditional probabilities to obtain the probability of reaching each depth.

Both empirical priors use full-width fit anchors at each k. The pooled
prior uses no per-request inputs. The workload prior is allowed the offline
workload label, which a production router might only have for explicitly
tagged traffic. Native and calibrated confidence use only the drafter
scores. Each model is evaluated on the same fixed-k visited anchors with
at least k captured positions remaining. This keeps capture truncation out
of the count target. The availability check is applied offline and supplies
no feature to the predictors or the allocation simulation. The held-out
set is reused from the prior feedback pilot.

| k | Held-out steps | Pooled prior MAE | Workload prior MAE | Native MAE | Calibrated MAE | Native exact | Calibrated exact |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 4,218 | 1.106 | 0.963 | 0.567 | 0.564 | 66.4% | 66.2% |
| 5 | 3,499 | 1.800 | 1.649 | 0.926 | 0.921 | 56.0% | 56.4% |
| 7 | 3,190 | 2.164 | 2.018 | 1.182 | 1.168 | 49.7% | 50.0% |

MAE uses the posterior median and exact accuracy uses its mode.
The test excludes 20, 34 and 59 short steps at k=3, 5 and 7 respectively.
At k=7 the native MAE was 0.981 on 1,761 chat steps and 1.431 on 1,429
multilingual-code steps. The normalized ranked probability score (mean Brier
score over all k survival thresholds) improved from 0.1160 native to 0.1144
calibrated at k=7. Mean ten-bin calibration error across these thresholds
improved from 3.53 to 1.52 percentage points. The
[prediction data](../results/qwen3-4b/acceptance-cdf/prediction.json) gives
per-workload counts, fit sizes, prior results and reliability bins for all k.

### Verification allocation on the same prompts

We replayed the original mixed queue at concurrency 16. Each policy had the same
average number of draft slots available per active request at each batch step.
Uniform allocation gave every active request its mean budget. The confidence
policies used survival probabilities to choose prefixes across requests,
from zero to seven draft positions, for that same batch budget. All arms
consumed the same 12,262 greedy target positions after the first emitted
token. An arm that finishes in fewer steps consumes fewer total draft slots.

| Mean draft slots per active request | Uniform tokens/step | Native tokens/step | Calibrated tokens/step | Native vs uniform |
|---:|---:|---:|---:|---:|
| 3 | 2.893 | 3.217 | 3.199 | +11.2% |
| 5 | 3.471 | 3.705 | 3.693 | +6.7% |

The k=3 native and uniform results reproduce the archived feedback pilot.
Calibration improved the probability estimates while slightly decreasing
verification efficiency relative to native confidence in both queue cells.
This supports using native confidence as the reference ranking signal for a
live test. The trace simulation models neither the cost of computing the
scores nor target batch latency. It does not establish wall-clock gains,
performance under sampling, or generalization beyond these two workloads.
[Original feedback pilot](../results/qwen3-4b/feedback-pilot/4107305/README.md)

## Provenance

The target is `Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c`
and the drafter is
`RedHatAI/Qwen3-4B-speculator.dspark@bdffaa5f011da5a1a58ad841a1f6ced3e87f2f23`.
The serving gate was Slurm job 4052199 and the greedy trace study was
4052179. Both use source revision `75e9f01d7df03acf360c461c2c7ea1cdaeb4751d`.
The serving snapshots and original replay aggregate are available at
archive revision `2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9`.
Native confidence came from job 4107305 at capture revision
`641a66293c1feaefec5224f8207c8aa7a8db3b52`.
[Serving gate and snapshot files](../results/qwen3-4b/workload-shape/gate-20261127-4052199/) ·
[Trace inputs and hashes](../results/qwen3-4b/workload-shape/full-20261127-4052179/) ·
[Native confidence archive](../results/qwen3-4b/feedback-pilot/4107305/)

This analysis ran on one CPU for 20 seconds and used zero GPUs. The Linux
x86 transfer node required a pinned x86 interpreter. The first CPU attempt
exited at startup because it inherited the ARM login-node interpreter.
Clariden job 4114911 checked the archived input hashes and used analysis source
`b94973a7118c7928a287797591be9fc5d1b606b6`.
The CPU output, exact source bundle, dependencies and submitted script are
preserved under
`/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/qwen3-4b-acceptance-cdf-20261205`.
The SHA-256 of the archive manifest is
`31d6b9071bafd70bb57a275c4cca2effbb64b0d65e28e238cdfba01f6ad786cd`.
The original prompt and token traces remain in their original Clariden archive.
[Analysis protocol and scripts](../experiments/qwen-acceptance-cdf/) ·
[CPU provenance](../results/qwen3-4b/acceptance-cdf/provenance.txt)
