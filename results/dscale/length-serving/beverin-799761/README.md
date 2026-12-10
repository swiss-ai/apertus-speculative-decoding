# Fresh DFlash serving diagnostics on MI300A

The verifier executed exactly 8, 64 and 128 target positions at concurrency
eight for widths 1, 8 and 16. DFlash still proposed 15 drafts per active
request. All width-eight steps in the synthetic probe used unequal per-request
prefixes, across 20 Qwen3-4B steps and 15 Qwen3-8B steps. Width one matched
plain greedy output on all eight prompts per model. At widths eight and 16,
4B matched six of eight and 8B matched four of eight. Differences first
appeared at positions 23 and 43 for 4B and 3, 21, 27 and 27 for 8B, all
before EOS. Ragged and full-width output agreed on all eight prompts per model.
The separate GH200 build also diverged before EOS. [Same-device probe](compatibility.json) · [GH200 check](../clariden-4153023/README.md)

## Measured step costs

Beverin job 799761 measured 2,560 cells on one physical MI300A with eager
BF16 TP1 vLLM V2 `0.26.0+apertus1p5.rocm`. Each model and workload covered
active counts one through eight, integer widths one through 16, and two passes
for every profiled policy. The policies were uniform and D-cut on both models,
plus the frozen isotonic confidence controller on 8B. Measurements used the
first eight development prompts per workload, the contract's two EOS IDs,
and a cap of 64 newly generated tokens per request.

Values are medians of the two per-pass median C8 step wall times in
milliseconds. Wall timing includes phase instrumentation, feature transfer
and controller overhead. Per-cell files retain host and GPU timings for
proposal, feature extraction, prediction, allocation, packing, target
forward and logits, plus executed positions and observed committed tokens.
[Per-cell costs](diagnostic-costs.jsonl)

| Target | Workload | Policy | Width 1 | Width 8 | Width 16 |
|---|---|---|---:|---:|---:|
| 4B | GSM8K | Uniform | 24.33 | 29.05 | 29.80 |
| 4B | GSM8K | D-cut | 25.71 | 30.33 | 31.01 |
| 4B | HumanEval | Uniform | 24.64 | 29.09 | 29.80 |
| 4B | HumanEval | D-cut | 25.59 | 30.50 | 31.09 |
| 8B | GSM8K | Uniform | 25.24 | 30.41 | 31.93 |
| 8B | GSM8K | D-cut | 26.99 | 31.98 | 33.18 |
| 8B | GSM8K | Isotonic confidence | 27.35 | 32.40 | 33.47 |
| 8B | HumanEval | Uniform | 25.45 | 30.62 | 32.25 |
| 8B | HumanEval | D-cut | 27.27 | 32.22 | 33.54 |
| 8B | HumanEval | Isotonic confidence | 27.14 | 32.04 | 33.43 |

## Frozen timing choice and confirmation diagnostic

Development confirmed width 16 as the highest projected-rate width for both
finalists, 4B D-cut and 8B isotonic confidence, and for both uniform controls.
The runtime-tuned D-cut control chose among widths 4, 8, 12 and 16 using
expected progress per measured step. The selection used only frozen
development cohorts, fitted artifacts and certified development captures.
All development cohort digests matched the separate archived study before
the timing lane received any confirmation outputs.
[4B settings](4b-settings.json) · [8B settings](8b-settings.json) · [Development cohort audit](development-cohort-audit.json)

These estimates divide confirmed replay progress by measured instrumented
step time on the build that failed greedy fidelity. Values are projected
committed tokens per second. The reference-stable subset supplies the
trajectory sensitivity.

| Target | Cohorts | Finalist | Tuned D-cut | Fixed uniform |
|---|---|---:|---:|---:|
| 4B | All | 1,513.89 | 1,522.53 | 1,573.99 |
| 4B | Reference-stable | 1,519.50 | 1,532.27 | 1,578.84 |
| 8B | All | 1,402.58 | 1,408.92 | 1,459.07 |
| 8B | Reference-stable | 1,425.47 | 1,430.84 | 1,482.79 |

Matched live/replay progress ratios were available for 48 of 512 development
cells on 4B and 253 of 768 on 8B. Capped greedy output or termination differed
in 928 of 1,024 repeats on 4B and 1,030 of 1,536 on 8B. The replay
diagnostic retains observed and replay committed tokens per request-step,
available ratios, and the reason for each absent ratio.
[Development replay diagnostics](replay-diagnostics.jsonl)

| Target | Confirmation cohorts | Missing finalist cells | Missing tuned D-cut cells | Missing fixed cells |
|---|---|---:|---:|---:|
| 4B | All | 13 | 22 | 13 |
| 4B | Reference-stable | 13 | 21 | 13 |
| 8B | All | 11 | 20 | 11 |
| 8B | Reference-stable | 10 | 18 | 10 |

The corrected greater-than-5% criterion is unevaluable for both models.
Packed execution passed, but greedy fidelity failed and each policy lacked
replay correction factors for cells used in the projection. Neither model
qualified for the paired C8 trial. Useful output throughput and p95 trial
latency therefore have no live measurements.
[4B diagnostic](4b-gate.json) · [8B diagnostic](8b-gate.json) · [4B confirmation audit](4b-confirmation-cohort-check.json) · [8B confirmation audit](8b-confirmation-cohort-check.json)

## Reproducibility and accounting

All six GPU measurements completed before 799761's host Python failed to
import `perf_counter_ns` during final checksum preparation. CPU-only job
799824 verified the complete profile copy, reconstructed the probe summary
with the pinned runtime, and sealed the development choices. Slurm allocated
2.9878 GPU-hours to 799761, with 0.6986 GPU-hours bound to its six one-device
steps including 0.5783 GPU-hours for the two profile steps. Slurm reserved
0.0556 GPU-hours for the 50-second CPU recovery, which used no GPU steps.
The confirmation diagnostic ran locally from checksummed copies of the
immutable inputs, using the same diagnostic code. The queued duplicate
800144 was canceled before allocation.
[799761 accounting](accounting-799761.psv) · [799824 accounting](accounting-799824.psv) · [800144 accounting](accounting-800144.psv) · [4B local runtime](4b-local-accounting.txt) · [8B local runtime](8b-local-accounting.txt) · [Provenance](provenance.json)
