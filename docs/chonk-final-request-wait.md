# How much could earlier first tokens shorten Yu’s measured Chonk rounds?

There is a useful difference between the two historical k=3 runs on the frozen SFT v0.2 target. In the slowest round, the final request spent about 230 s reaching its first token with the matched v0.2 drafter and about 70 s with the older v0.1 drafter. We recovered the same interval for the final request in each of the other seven rounds from the vector chart in Yu’s November 24 report. The drafter runs used different nodes and dates. Interpret each sensitivity within its own run. [Source, page 2](https://swissai-initiative.slack.com/archives/C0C2QMYCQ5B/p1795530126166369) · [All 16 chart readings](../results/chonk/nov24-last-finisher-20261128/last-finishers.csv)

## Sensitivity of the slowest round

Suppose the historically last-finishing request in every round reaches its first token a fraction *f* earlier, while taking exactly as long to generate its remaining tokens. Given printed round duration *T* and charted first-token interval *W*, that request would finish at *T − fW*. The maximum of these eight values is a **lower bound on the new slowest round** and gives an **upper bound on the time saving** under this assumption. Any of the other 255 requests in a round can become the last finisher. Their times are absent from this chart.

| Reduction in the eight first-token intervals | Slowest round at least (older drafter, 419 s baseline) | Saving at most | Slowest round at least (matched drafter, 411 s baseline) | Saving at most |
|---:|---:|---:|---:|---:|
| 25% | ≈402 s | 4.2% | ≈354 s | 14.0% |
| 50% | 384 s | 8.4% | 296 s | 28.0% |
| 100% | 349 s | 16.7% | 255 s | 38.0% |

With the matched drafter, round 7 sets the bound until roughly 61% of the first-token intervals are removed. Round 6 then sets it until roughly 85%, after which round 1 limits the gain. If **only round 7** benefits, the untouched 312 s round 6 caps the saving at **99 s (24.1%)**. With the older drafter, round 7 sets the bound throughout. At least 41 s of round 7's 230 s interval (about 18%) must disappear to save 10% against the historical matched run, before considering other requests. [Scenario output and crossover fractions](../results/chonk/nov24-last-finisher-20261128/scenario.json)

Time to first token includes admission, prefill and service overhead. Taking it to zero deliberately sets a favorable ceiling. Earlier admission can also alter batching, preemption and post-first-token speed. The paper decision requires all requests' timings at equal memory versus tuned compact replay with adaptive draft length. The historical fixed-k chart cannot price that comparison. [Chonk execution plan](chonk-rollout-decision.md)

## Reading the chart

The extractor verifies the PDF SHA-256, converts page 2 to SVG using Poppler, calibrates each chart’s axis to the centers of its 0, 200 and 400 s labels, and identifies each round from its printed row number and total. It reads the midpoint of the gap between the pale and solid segments, or the solid segment’s starting edge when the pale segment is absent. The uniform gap spans about 4.6 s, so choosing either edge instead would move the split by about 2.3 s. The estimated intervals are rounded to whole seconds. All bar endpoints reproduce the printed totals within 1.1 s. The round 7 splits reproduce the text’s independent 70 + 349 s and 230 + 182 s decompositions. The latter sums to 412 s while the printed round total is 411 s. The scenarios use printed totals consistently. [Source identity and original run settings](../results/chonk/nov24-handover/source.json)

Run from the repository root with the original PDF and a new output directory. The extraction used Poppler 24.02.0.

```bash
python3 experiments/chonk-rollout/final_request_wait.py Chonk_DSpark_Drafter_Drift_11_24.pdf NEW_OUTPUT
```
