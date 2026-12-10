# Fresh confirmation and serving decision — drafts for Faruk

## Channel headline for #swiss-ai-spec-decode

Attach [the confirmation retention figure](../length-confirmation-799779/confirmation-retention.png).

```text
Qwen3-4B and 8B DFlash — better length predictions, no serving trial

• Adding prefix statistics to the MLP raised exact accepted-length accuracy by 2.2 percentage points on 4B and 1.4 on 8B.
• At eight slots, the selected policy matched D-cut on 4B. The 8B gain was +0.02% in committed tokens per step (95% interval −0.08% to +0.11%).
• Both engine builds reduced verifier work at lower budgets. Packed DFlash diverged from plain greedy generation before EOS on both.

Details (setup, decision rule, caveats, compute, links) in the thread 🧵
```

## Thread reply for #swiss-ai-spec-decode

Attach [the confirmation prediction figure](../length-confirmation-799779/confirmation-prediction.png).

```text
Yu, we tested the two ideas separately on Qwen3-4B and 8B with their pinned DFlash heads. Four models crossed the original MLP and a 64-unit GRU with and without three running confidence/entropy statistics and the generated-token offset. All used the same loss, optimizer, 20 epochs and three seeds. We verified the original replay first, then evaluated 48 fresh GSM8K and 48 fresh HumanEval prompts per target under greedy, thinking-off generation. The fresh held-out comparison covered 4,687 request-steps on 4B and 4,799 on 8B.

How accurate? The GRU with statistics got the exact count on 25.2% of 4B steps and 25.6% of 8B steps, missing by 1.82 and 1.76 tokens on average. Plain confidence scored 24.3% and 24.1% exact. Four-fold development selection rewarded accuracy at each of the 15 draft depths. It picked plain confidence on 4B and calibrated confidence on 8B. The calibrated 8B predictor estimated a 27.8% chance of reaching the eighth draft, against 28.3% observed. Plain confidence estimated 22.8%.

What does the scheduler gain? At eight verifier slots, 8B calibration kept 23,586 accepted drafts to D-cut’s 23,580. Both selected policies needed eight slots to match eight-slot D-cut on confirmation. Development had picked nine slots for 8B. That gave 3.88% more committed tokens per step (95% interval 3.55% to 4.24%) and used 12.5% more slots. On reference-stable steps the equal-budget 8B gain was 0.00% (−0.08% to +0.08%). Intervals resample whole prompts within workload.

For serving, halving the width from 16 to eight at concurrency eight reduced the target forward from 128 positions to 64. It saved 0.59–0.69 ms per 4B step and 1.07–1.38 ms per 8B step on the dedicated MI300A. With measured costs, development selected width 16 for both candidates and both fixed baselines. On the fresh trajectories the uncorrected projections trailed runtime-tuned D-cut by 0.57% on 4B and 0.45% on 8B. The correction could not be computed because several live cells diverged from replay. Packed DFlash diverged from the plain greedy target before EOS on both MI300A and GH200. Our rule requires greedy agreement and a corrected gain above 5% over both baselines. Neither model advanced to a live trial. Keep draft-confidence ranking as the baseline.

Compute covered four fresh model/workload cells and 2,560 dedicated timing cells. The study used 21.337 allocated GPU-hours including retries and failures (20.312 MI300A and 1.024 GH200). Across 27 Slurm jobs, six exited with failure, one timed out and seven were canceled. The profiling job saved every timing cell before its summary failed. The CPU recovery verified all cells. No deployment was promoted. The original capture used a separate 1.316 MI250X compute-die-hours.

Write-up and accounting https://github.com/swiss-ai/apertus-speculative-decoding/blob/aabfaf5eb7ddeed5d5cf5d5d2f8200f0a8e7b1ef/results/dscale/length-study-20261210/README.md
Fresh figures, measurements and provenance https://github.com/swiss-ai/apertus-speculative-decoding/tree/aabfaf5eb7ddeed5d5cf5d5d2f8200f0a8e7b1ef/results/dscale/length-confirmation-799779
Timing cells, replay checks and serving decision https://github.com/swiss-ai/apertus-speculative-decoding/tree/aabfaf5eb7ddeed5d5cf5d5d2f8200f0a8e7b1ef/results/dscale/length-serving/beverin-799761
```
