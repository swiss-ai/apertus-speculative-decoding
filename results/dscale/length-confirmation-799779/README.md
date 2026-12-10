# Fresh Qwen3 confirmation — accepted-length prediction and verification budgets

**Draft confidence remains the scheduler baseline to beat.** At eight verifier slots per active request, the development-selected 4B policy was D-cut itself. On 8B, calibrated confidence kept six more accepted drafts than D-cut across 4,799 request-steps. The gain in committed tokens per step was **+0.02%** (paired 95% interval **−0.08% to +0.11%**). Both selected policies needed eight slots to match D-cut at eight on the pooled confirmation set. [All paired comparisons and workload tables](measurements.md)

| Target | Frozen predictor | Exact accepted-length accuracy | MAE in tokens | Mean depth Brier | Committed tokens per step at eight | Smallest matching confirmation budget |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-4B | D-cut confidence | 24.3% | 1.81 | 0.0789 | 5.944 | 8 |
| Qwen3-8B | Calibrated confidence | 21.3% | 1.85 | 0.0778 | 5.915 | 8 |

## How well can we predict the accepted length?

![Exact accepted-length accuracy on fresh confirmation prompts](confirmation-prediction.png)

The four-way test supports adding pre-verification statistics to the original MLP. Exact accuracy rose by **2.2 percentage points on 4B** (95% interval 1.1 to 3.2) and **1.4 points on 8B** (0.4 to 2.4). With the added statistics in both models, replacing the MLP with a GRU reduced mean absolute error by 0.16 and 0.15 tokens, respectively. The corresponding exact-accuracy differences were inconclusive. The GRU with statistics scored 25.2% exact on 4B and 25.6% on 8B, with mean absolute errors of 1.82 and 1.76 tokens. At eight slots it retained fewer accepted drafts than D-cut on both targets. The 8B progress difference of −0.51% had an interval from −1.15% to +0.09%.

On 8B, plain confidence scored 24.1% exact with a Brier score of 0.0826. Calibration improved the Brier score to 0.0778 while reducing exact accuracy to 21.3%. The four-fold development selection used Brier across the 15 draft depths. Exact length uses the rounded sum of coherent reach probabilities. The depth table reports predicted and observed reach by workload, target, slice and method, including every neural seed. [Depth calibration](depth-calibration.csv) · [Frozen predictor fits](../predictor-independent-4152382/README.md)

## What do the predictions buy at a fixed budget?

![Accepted drafts retained versus verification budget on fresh confirmation prompts](confirmation-retention.png)

At eight slots D-cut kept 23,171 of 25,537 accepted drafts on 4B and 23,580 of 26,033 on 8B. The 8B calibrated policy kept 23,586. Isotonic calibration preserves confidence order, and admission order breaks the new ties it creates. On reference-stable steps the pooled 8B gain was 0.00% [−0.08%, +0.08%]. Dropping each prompt in turn and rebuilding cohorts gave pooled eight-slot gains from −0.03% to +0.05% on all eligible 8B steps and −0.07% to +0.06% on stable steps. The hindsight ceilings for equal-budget progress gains were +4.31% on 4B and +4.55% on 8B.

Development selected eight slots on 4B and nine on 8B to meet eight-slot D-cut progress. At its frozen nine-slot budget, 8B calibration gained 3.88% [3.55%, 4.24%] in committed tokens per step while spending 12.5% more slots. The same comparison gained 4.32% [3.93%, 4.75%] on reference-stable steps. These estimates follow recorded full-width trajectories and include one committed anchor per request-step. Serving speed also depends on the executed shape, controller cost, greedy agreement and future trajectories. [Development freeze](../length-development-4152383/README.md) · [Exploratory archive study](../length-exploratory-4151818/README.md)

## Data, uncertainty and reproduction

All 48 fresh GSM8K and 48 fresh HumanEval prompts contributed eligible steps on each model. The two targets shared source IDs. Generation used pinned Qwen3/DFlash checkpoints, original feature projections, greedy decoding with thinking disabled, natural EOS and a 512-token cap. The fresh plain references came from vLLM on MI300A. The original references came from GH200. The reference-stable subset requires agreement with the teacher-forced verifier at the anchor and all 15 successors. It contained 4,301 of 4,687 steps on 4B and 4,396 of 4,799 on 8B. [Split, eligibility and capture provenance](../length-replay-20261210/README.md)

Intervals use 2,000 paired whole-prompt resamples stratified by workload, conditional on observed cohorts. Each leave-one-out run rebuilt the affected cohorts. Every policy kept zero drafts at width one, recovered the full accepted prefix at width 16 and obeyed the common slot budget. The pooled values are step-weighted. The JSON files contain prediction metrics, uncertainty, all 16 budgets, workload and reference-stable results, and leave-one-out sensitivities. [4B results](4b.json) · [8B results](8b.json) · [Frozen protocol](../../../experiments/dscale/length-study.md)

The candidate and progress-budget freeze completed at 18:46 CET on December 10, 2026. Fresh confirmation capture finished at 20:38, and Beverin job 799779 evaluated it at revision `2583b220648f79ce627dbdc8a0a494cbba6738ce` from 21:10 to 21:12. It used CPU code for 155 seconds on a whole node allocated 192 CPUs and four MI300A devices (8.267 allocated CPU-hours and 0.172 allocated GPU-hours). The original CPU transfer-partition reservation 4153015 was canceled before allocation. Fresh capture used 14.793 allocated MI300A GPU-hours across attempts. Fresh predictor fitting and the development freeze used 2,212 allocated CPU-seconds and zero GPUs. [Submission](submit-command.txt) · [Accounting](accounting.psv) · [Archive checksums](archive-files.sha256)

Protected archive `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/dscale-length-report/runs/799779`, manifest SHA256 `be12b7cc7ed739a5a5ac4f0cb51f75f9aeb935b9686cdd561d8d5606e7403441`. The archive retains the batch script, exact command, package versions, per-cohort records and original JSON bytes. The Git copy of the submission command omits one trailing space. Render both figures with `python experiments/dscale/plot_length.py Confirmation results/dscale/length-confirmation-799779 NEW_DIRECTORY`.
