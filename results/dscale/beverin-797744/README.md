# DScale fixed-budget replay on Qwen3-4B and Qwen3-8B

DScale improved committed tokens per request-step over uniform verification by **15.98% on 4B** and **16.75% on 8B**. D-cut’s draft-probability ranking beat DScale by **3.28%** and **2.12%** at the same budget. A perfect allocator had **7.72%** and **6.60%** pooled headroom over DScale, clearing the frozen 5% threshold for investigating prediction. The same ceilings over D-cut were **4.30%** and **4.38%** across all eligible held-out steps, and just above 5% in the reference-stable subset. The tested policies fell short of the separate 5% gate for a serving trial. [Frozen replay protocol](../../../experiments/dscale/README.md)

## Held-out comparison

Each model used the published 16-slot DFlash drafter and greedy, thinking-off Qwen3 trajectories with a 512-token cap. Each of the four model/workload cells supplied 32 distinct prompts, 16 for training and 16 for testing. We trained one DScale predictor per target. Eight concurrent requests could enter each replay cohort. At each recorded step, the fixed-budget policies spent eight verification slots per active request on average, including one anchor. D-cut here is its cumulative draft-probability ranking at that fixed budget. Its served system additionally chooses the budget from a step-cost profile. [DScale reproduction scope](../../../docs/dscale-reproduction.md) · [D-cut paper](https://arxiv.org/html/2607.14647v1)

| Model and workload | Held-out request-steps | Count R² | Count MAE | Uniform | DScale | D-cut ranking | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4B GSM8K | 535 | 0.579 | 2.163 | 5.032 | 5.794 | 5.936 | 6.204 |
| 4B HumanEval | 677 | 0.521 | 2.366 | 5.064 | 5.905 | 6.137 | 6.391 |
| **4B pooled** | **1,212** | **0.545** | **2.276** | **5.050** | **5.856** | **6.049** | **6.309** |
| 8B GSM8K | 584 | 0.573 | 2.335 | 5.091 | 5.791 | 5.918 | 6.221 |
| 8B HumanEval | 739 | 0.597 | 2.187 | 4.992 | 5.949 | 6.072 | 6.303 |
| **8B pooled** | **1,323** | **0.588** | **2.252** | **5.036** | **5.879** | **6.004** | **6.267** |

Policy columns give committed tokens per active request-step, including the anchor. Count accuracy uses the sum of raw sigmoid outputs and scores the number of accepted drafts. Cumulative-minimum scores give pooled R² of 0.556 and 0.598. The paper reports about 0.68 and 0.70 on its own validation set. Global allocation using DScale’s scores gained 0.01% and 0.09% over Algorithm 1, indicating that changing the allocation rule alone recovered little on these traces. [4B counts](4b/comparison.json) · [8B counts](8b/comparison.json) · [DScale paper](https://arxiv.org/html/2609.37532v1)

![Held-out draft retention by allocation policy](retention.png)

The initial DScale widths averaged 5.81 and 6.05 slots on 4B and 8B. Raising the budget to eight via Algorithm 1 moved accepted-draft retention from 71.34% to 85.68% and from 73.99% to 85.10%, respectively. Uniform width eight retained 71.44% and 70.39%. D-cut retained 89.07% and 87.28%. The oracle retained 93.65% and 91.87%. Retention divides accepted drafts by the accepted draft count with all 16 slots available.

## Sensitivity and implications

The hindsight bound over DScale exceeded 5% in all four cells, ranging from **5.96% to 8.23%**. Rebuilding each cohort after dropping one held-out prompt kept that bound above 5%, with a minimum of 5.22%. D-cut led DScale in every such comparison, with gains from 1.18% to 4.49%. In the full sample, 8B GSM8K alone had a hindsight bound above 5% over D-cut (5.12%). [4B prompt sensitivity](4b/sensitivity.json) · [8B prompt sensitivity](8b/sensitivity.json)

The Hugging Face verifier reproduced 18,443 of 18,510 archived greedy tokens on 4B and 19,406 of 19,466 on 8B. The stricter control retained a step only when the verifier matched its anchor and all 15 successors under teacher forcing. This kept **1,134 of 1,212** held-out steps on 4B and **1,247 of 1,323** on 8B, with all 16 held-out prompts still represented in each cell. D-cut still led in all four cells, with pooled gains over DScale of 3.25% and 2.29%. The pooled hindsight bounds over D-cut rose to 5.02% and 5.05%. [4B stable control](4b/comparison.json) · [8B stable control](8b/comparison.json)

Mean full-width progress was 6.668 and 6.733 committed tokens per step. Spearman correlation between the mean draft top-two logit gap and accepted prefix length was 0.750 and 0.777. At uniform widths 4, 8 and 16, committed tokens per step were 3.279, 5.050 and 6.668 on 4B, and 3.255, 5.036 and 6.733 on 8B. These widths reuse the logged full-width anchors. Cohort membership and future anchors remain part of the replay assumptions. [4B descriptive metrics](4b/motivation.json) · [8B descriptive metrics](8b/motivation.json)

For large MoEs, use tuned draft-confidence ranking as the acceptance baseline. A systems claim still needs measured expert-parallel verifier and communication time under matched verification budgets. The dense-model replay covers accepted-prefix prediction and verification allocation. Items outside its scope include the paper’s live latency and throughput benchmarks, graph optimizations, and MATH500 and MBPP workloads. [Large-MoE evidence and remaining test](../../../docs/dscale-reproduction.md#what-remains-open-at-large-moe-scale)

## Execution and reproduction

Beverin job **797744** completed at 12:26:05 CET on December 10, 2026, taking 9 min 37 s on one exclusive MI250X node. Its compute step bound four GPU compute dies with 64 GiB apiece and assigned each model/workload cell its own device. Both real-weight smoke tests produced finite DFlash features and matched 30/32 and 31/32 archived reference tokens for 4B and 8B. Job **797739** used 15 s before a container working-directory error. It produced no capture. Slurm allocated eight compute dies at the node level for each job, giving **1.316 allocated compute-die-hours** across the two jobs. The original Clariden job 4107479 received no allocation. [Slurm accounting](accounting.psv)

The successful source is `48cbc86b115bee2d05915e312ba28495a605a55c`. For the GPU recipe, see the [Beverin launcher and frozen inputs](../../../experiments/dscale/README.md#reproduction). The protected CAPSTOR archive preserves launch and step accounting, model and corpus checks, all captures and projection matrices, predictor weights, and the exact runtime and source. The [provenance record](provenance.json) binds both run archives and the shareable aggregates to their hashes. The chart was rendered with Python 3.13.5 and Matplotlib 3.11.1.

```sh
result=results/dscale/beverin-797744
python experiments/dscale/plot.py \
  "$result/4b/comparison.json" "$result/8b/comparison.json" /tmp/dscale-retention.png
cmp "$result/retention.png" /tmp/dscale-retention.png
```
