# Routing evidence from verified MoE proposals

A previous anchor's expert routes did little to improve the fixed-budget confidence allocation. On DeepSeek-V4-Flash (284B total, 13B active), the two trial placements saved **0.028–0.042%** of the modeled busiest-rank assignments on coding and math. On Qwen3.6-35B-A3B DFlash, the change was within **±0.006%**, and committed tokens fell **0.86–0.99%**. Even hindsight saved at most **0.26%** across a workload when a swap had to preserve committed tokens and nearly match the distinct-expert count. The frozen 5% count-saving gate closes this particular prefix-swap rule. [Frozen comparison](../../../experiments/moe-rank-traces/verified/README.md) · [DeepSeek model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)

![Busiest-rank assignment reductions for the prior-anchor policy and the best matched local swap under two assumed placements](rank-load.png)

Each entry in a pair gives **contiguous / round-robin** placement on two hypothetical ranks. Positive load savings mean fewer assignments. The causal policy used current draft-token probabilities and each request's previous verified anchor. The baseline used the fixed-budget D-cut prefix ranking.

| Verification trace | Blocks with a matched swap, of 1,500 | Baseline committed tokens | Causal load saving | Causal committed-token change | Causal change in distinct experts | Best matched hindsight load saving |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4-Flash MTP · coding | 370 | 8,484 | +0.035% / +0.034% | +0.29% / +0.42% | +0.027% / +0.013% | 0.114% / 0.139% |
| DeepSeek-V4-Flash MTP · math | 194 | 6,835 | +0.042% / +0.028% | +0.32% / +0.16% | +0.067% / +0.034% | 0.062% / 0.073% |
| Qwen3.6-35B-A3B DFlash · HumanEval | 1,318 | 59,759 | −0.006% / +0.005% | −0.99% / −0.86% | −0.136% / −0.101% | 0.247% / 0.251% |

**What the hindsight bound covers.** Starting from the confidence allocation, transfer one slot or one quarter of the full block width between a single pair of requests. Keep realized committed tokens equal and total distinct experts across layers within 0.5% of the baseline. A block with no such alternative retains the baseline. Even restricting the denominator to blocks where at least one matched alternative existed, the hindsight savings range from 0.26% to 0.47%. Other candidate sets and other placements could give different bounds. [DeepSeek coding blocks](ds-coding-blocks.csv) · [DeepSeek math blocks](ds-math-blocks.csv) · [Qwen coding blocks](qwen-he-blocks.csv)

**Capture and validation.** The three slices contain 27,876, 64,958 and 68,668 request-rounds respectively. The analysis joined every round across acceptance, per-position draft probabilities and actual target routes, including rejected slots. All 1,470,024 routed positions passed the position, acceptance-mask and per-layer top-k checks. The sampled blocks include 4,595, 3,841 and 10,150 request-rounds, with an average budget of two verification slots per request on DeepSeek and eight on Qwen in each block. Individual widths varied, and every request retained at least its anchor. Sampling used a frozen hash of source and block ID. The choices are replayed one step at a time on the published full-width history. [Published traces](https://huggingface.co/datasets/Doubleword/specdec-calibration/tree/fafa8dc5cd0bd80c8d6ed91f4f84a48255694a8b) · [Checks, included counts and totals](summary.json)

**What remains open.** The archive supplies batch membership as seen by its recorder. For DeepSeek, the publisher describes expert parallelism across two ranks with attention data parallelism, and the recorder's local batch can omit requests processed on the other rank. Physical expert placement, synchronized rank timings, dispatch bytes and actual counterfactual step latency are unavailable. The sum of the busiest rank's assignments across layers is a count proxy. A system-level claim still needs measured verifier time on complete distributed cohorts, and a controller that gains useful tokens per second against a strong confidence baseline. These results narrow the case for using the last anchor to reduce rank imbalance. [Earlier GLM target-only replay](../glm52-heldout-dec04/README.md)

The replay used a local CPU and zero GPU jobs. It ran at `20f735b7b`; the source manifest pins the dataset revision and SHA256 of every input. [Reproduction commands](../../../experiments/moe-rank-traces/verified/README.md#reproduce) · [Input checksums](../../../experiments/moe-rank-traces/verified/inputs.json)

## How much can better acceptance estimates buy at the same budget?

In an exploratory follow-up, we removed the rank-load and expert-footprint constraints. We asked how many more committed tokens a predictor could recover if it could choose **any** prefix widths. This gives an exact upper bound for these recorded decisions, conditional on preserving the verification budget and full-width histories. We also fitted depth-specific probability calibration on separate prompts to see how much of that bound was attainable with the available draft probabilities. [Secondary protocol](../../../experiments/moe-rank-traces/verified/README.md#exploratory-analysis-of-acceptance-headroom)

![Held-out calibration gains and the perfect-information bound at the same verification budget](acceptance-headroom.png)

| Held-out workload | Original blocks retained | Uniform | Confidence ranking | Calibrated ranking | Perfect acceptance knowledge | Calibration gain over confidence | Upper bound over confidence |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4-Flash MTP · coding | 514 | 2,862 | 2,813 | 2,871 | 2,964 | +2.06% | +5.37% |
| DeepSeek-V4-Flash MTP · math | 843 | 3,805 | 3,810 | 3,842 | 3,981 | +0.84% | +4.49% |
| Qwen3.6-35B-A3B DFlash · HumanEval | 800 | 26,183 | 31,019 | 31,007 | 32,646 | −0.04% | +5.25% |

The four policy columns count committed tokens, including anchors, in the same blocks. Calibration gained only nine tokens over uniform on DeepSeek coding (+0.31%). On Qwen the raw draft probabilities already beat uniform by 18.47%. Across the original 1,500 blocks per workload, before the held-out restriction, the corresponding perfect-information ceilings over confidence were 4.99%, 4.43% and 5.07%. The exact bound spends each available slot on an accepted draft whenever one remains in some request.

The calibration used 40 training prompts for each DeepSeek slice and 82 for Qwen. The held-out comparison kept complete recorded blocks whose every request came from the second half of prompt IDs. These blocks covered all 40 held-out DeepSeek prompts per workload and 74 of 82 on Qwen. Prompt order and peer composition can affect the estimate. The comparison uses recorded probabilities at temperature 0.6. These banks omit the hidden-state and vocabulary-logit projections needed to run DScale's predictor. None of the measured calibration gains clears 5%, even before charging controller overhead. A throughput claim would also require measured changes in step time. [Counts and split coverage](acceptance-headroom.json) · [Acceptance analysis source](../../../experiments/moe-rank-traces/verified/headroom.py)
