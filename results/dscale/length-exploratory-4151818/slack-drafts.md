# Exploratory archive replay for Faruk’s approval

## Slack channel headline — #swiss-ai-spec-decode

Attach [the budget sweep](exploratory-retention.png).

```text
Qwen3-4B and 8B exploratory replay — simple draft confidence remains competitive

Draft confidence predicted the exact accepted length on 23.4% of 4B steps and 25.1% of 8B steps.
At eight verification slots, the development-selected policy matched D-cut on 4B. The 8B gain was +0.13% in committed tokens per step (95% interval −0.10% to +0.36%).
Both selected policies needed eight slots on the held-out replay to match D-cut at eight.

Details (setup, decision rule, caveats, compute, links) in the thread 🧵
```

## Slack thread reply — #swiss-ai-spec-decode

Attach [the prediction figure](exploratory-prediction.png).

```text
Yu, we tested the recurrent head and added confidence statistics independently. We reproduced the original eight-slot counts and prediction errors, then evaluated on 1,212 held-out request-steps for Qwen3-4B and 1,323 for 8B. Both used the original greedy, thinking-off GSM8K and HumanEval trajectories, with up to eight active requests per batch. The uncertainty intervals resample entire prompts within workload.

We selected predictors using four prompt-disjoint development folds and mean squared error for the probability of reaching each draft depth. Draft confidence won on 4B and calibrated confidence won on 8B. Adding statistics reduced the neural models’ mean absolute error on both targets. The GRU with statistics missed the count by 1.96 tokens on 4B and 1.94 on 8B, compared with 1.81 and 1.84 for plain confidence.

With eight slots, 8B calibration kept 6,630 drafts to D-cut’s 6,620. That difference is inconclusive. On steps where the verifier reproduced the reference trajectory, the gain was +0.03% (95% interval −0.18% to +0.23%). Development had selected nine slots for 8B to match D-cut at eight. That choice delivered 4.82% more committed tokens per step on the holdout and spent 12.5% more slots.

These are counterfactual steps on recorded full-width trajectories. The serving decision uses fresh prompts, measured verifier shapes and step time, and a corrected throughput gain above 5%. This archive analysis covered four model/workload cells and used 0.462 allocated CPU-hours, including one failed fit startup, with zero new GPU-hours. The original capture used 1.316 allocated MI250X compute-die-hours, including its failed launch.

Write-up and figures https://github.com/swiss-ai/apertus-speculative-decoding/blob/2c7efbc62615441dee63483c3346d95fa1400e45/results/dscale/length-exploratory-4151818/README.md
Measurements, commands and provenance https://github.com/swiss-ai/apertus-speculative-decoding/tree/2c7efbc62615441dee63483c3346d95fa1400e45/results/dscale/length-exploratory-4151818
```
