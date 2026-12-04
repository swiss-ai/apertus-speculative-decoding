# 70B thinking-off-trained reference for the matched-data experiment

For the existing epoch-10 DSpark head, the screening rule selected k=7 with one request and k=3 with 32 requests in both native rendering modes. These two deployment blocks selected settings for confirmation. The calibrated greedy check failed for both thinking-off arms in block 2, which limits the interpretation of their timed rates.

| Request rendering | Concurrency | Selected k | Plain output tok/s | DSpark output tok/s | Paired speedup |
|---|---:|---:|---:|---:|---:|
| Thinking off | 1 | 7 | 69.33 | 172.16 | 2.483× |
| Thinking off | 32 | 3 | 981.23 | 1,666.10 | 1.698× |
| Thinking on | 1 | 7 | 69.83 | 187.92 | 2.691× |
| Thinking on | 32 | 3 | 1,040.95 | 1,894.66 | 1.820× |

The rates are geometric means over six equally weighted workload slices and two independent four-GH200 deployments of each serving arm. Each plain/speculative pair used the same node. The frozen selection rule prefers k=3 whenever its rate is at least 95% of the faster setting. For thinking-on requests at C=32, k=7 was fastest at 1,906.47 output tok/s. The selected k=3 delivered 99.38% of that rate. The head was trained on thinking-off responses for all four rows. [Per-block, per-slice measurements and rule](selection.json)

Both blocks passed runtime and timing validation. Block 1 passed all four greedy correctness gates. Block 2 passed both thinking-on gates. For thinking-off requests, block 1 had a worst common-prefix fraction of 0.1273 between plain restarts. Subtracting the frozen 0.05 tolerance gave a floor of 0.0773. The measured k=3 and k=7 fractions were 0.1286 and 0.1304. In block 2 the plain-restart fraction rose to 0.2481, raising the floor to 0.1981. The measured fractions of 0.1284 and 0.1799 both failed this stricter calibrated check on both captures. Edit distance and completion length stayed within tolerance. [Block 1 gates](block-1/partition-1/correctness.json) · [Block 2 gates](block-2/partition-1/correctness.json)

Jobs 4097099 and 4097100 used source `58a2be4eaa782851d94614b8648539ab776c64fc`, target revision `aeba489e0809b4d72f8fc69701af66cd545f7ec3` and head SHA-256 `b3107c84eb21490e4435bac198dedce545ae026b9738da6238dede9652c7a297`. Five separate confirmation jobs (4103990–4103994) were pending at collection on December 4, 2026. Those jobs evaluate latency, reasoning-threshold speedup and correctness before any deployment claim. The one-epoch thinking-on-only and mixed heads require their own paired evaluations using matched training budgets. [Source and corpus provenance](block-1/partition-1/provenance.json) · [Campaign and decision criteria](../README.md)
