# Apertus 1.5 8B TP1 paired DSpark campaign

The campaign compares independently served plain Apertus 1.5 8B with both epoch-10 DSpark heads. Each block serves its arms sequentially on the same GH200. The specialist release decision tests whether the thinking-off head adds at least 10% throughput over the thinking-on head at concurrency 32 on confirmed thinking-off greedy traffic. It requires an interval excluding parity, acceptable latency, and passing correctness. [Campaign harness](../../../experiments/system-8b/dspark-paired/README.md)

## Native-mode smoke

The first smoke verified the native mode switch on plain 8B. Its thinking-on book arithmetic request reached the 1,024-token cap, so the gate stopped that allocation before timing. The retry used the campaign's 4,096-token math cap on a short public arithmetic probe. The pinned Jinja render, the served `/tokenize` response, and the prompt IDs returned by the live completion agreed exactly on all five deployments. Each deployment stopped naturally with the final answer in both modes. The thinking-on requests produced complete reasoning spans. [Stage receipts](stage-receipts.json)

| Deployment | Thinking-off output tokens | Thinking-on output tokens | Draft tokens accepted across both requests |
|---|---:|---:|---:|
| Plain | 276 | 1,024 | 0 |
| Thinking-off head, k=3 | 246 | 1,837 | 1,441 |
| Thinking-off head, k=7 | 276 | 909 | 940 |
| Thinking-on head, k=3 | 276 | 1,024 | 937 |
| Thinking-on head, k=7 | 276 | 1,144 | 1,174 |

Every retry deployment released GPU memory back to its startup level within the 64 MiB tolerance. The first plain control measured 6 MiB before launch and 7 MiB twice after teardown. All five deployments ran on the same physical GPU in `nid007267`.

| Slurm job | Stage | Node | Result | Allocated GPU-hours |
|---|---|---|---|---:|
| 4088664 | First native smoke | `nid007592` | Thinking-on completion reached the cap | 0.289 |
| 4088848 | Native smoke retry | `nid007267` | All five deployments passed | 1.247 |

The two smoke attempts used **1.536 allocated GPU-hours**. The first attempt ran `aa0a419c59a3ee2395a25c5bc0f592c0dac6d60b`. The retry and screen were pinned at `16caa303e9b372b75e70cea6238df62a5cf7975b`, which integrates the shared client and analysis source at `12e86cbdb85c146795f20791c548d28f9e136337`. The pinned runtime source is `2b85e5e0ced17720d251b77154e4eb7bf8cafd80`. The frozen corpus SHA-256 is `31d85972fe923b464c846ecc8ca01ee7d3722e9adcd9de8a1ba6a10a50809e0b`. [Runtime and model identities](../../../experiments/system-8b/dspark-paired/runtime.json)

## Screen

Slurm accepted screen blocks 1 and 2 as jobs **4089519** and **4089520** after the retry passed. Each job requests one exclusive four-GH200 Clariden node for six hours on the normal partition under `d_research_serving`. The five timed arms share one GPU within each block and reverse order across the two blocks. Both jobs were pending when the stage receipts were captured. [Slurm submissions and source pins](stage-receipts.json)

The raw campaign is at `/capstor/store/cscs/swissai/infra01/speculative-decoding/paired-dspark-8b-20261202`. The stage receipts include Slurm accounting, exact launch commands, model and image checksums, and references to the complete raw checksum manifests for both smoke attempts. The screen, confirmation, and final shareable archive will use the same campaign receipt. [Receipt checksum](SHA256SUMS)

Slurm test-only estimates for the same screen launch were 22:42 CET on `d_research_serving` and 18:57 CET on `infra01`. Clariden accepted the account update for both pending jobs and kept their job IDs. The start projections continued to change after the update. [Account update receipt](screen-account-update.json)

On December 3, Clariden accepted adding the ordinary `preemptable` partition alongside `normal` for the same two pending jobs. Test-only forecasts on `infra01` showed 22:45 CET in `normal` and 16:47 CET in `preemptable` at six hours. Both jobs retained their six-hour limit and disabled requeue. An interrupted allocation remains in the raw archive, and any replacement reruns the whole logical block. [Partition update receipt](screen-partition-update.json)

Both jobs started on `preemptable` and were interrupted during their first timed deployment. They used 1.588 allocated GPU-hours and left partial results on project storage with a checksum manifest. The controller submitted full replacements **4097108** and **4097125** on the normal partition using the original benchmark revision. Only the complete replacement blocks will enter draft-length selection. [Preemption and recovery receipt](screen-preemption-recovery.json)

## Confirmation, December 5

Five same-GPU paired blocks finished at 22:41 CET (Slurm 4103829–4103833). All 780 planned timing cells passed validity checks. For greedily served requests, the screen selected k=7 at C=1 in both modes for both heads. At C=32 it selected k=3 except for the thinking-on head serving thinking-on requests, which retained k=7. At C=128 both heads ran at k=3. The sampled GSM8K and HumanEval cells used the same selected k values as the greedy cells, with temperature 0.7, top-p 0.8, top-k 20 and seeds 11, 29 and 47. [Frozen selection](confirmation/selection.json)

The table gives the median geometric-mean throughput ratio across the six slices, computed within each deployment block. All five paired effects are shown in block order. The nominal 95% deployment bootstrap intervals coincide with the observed minimum and maximum here.

| Candidate / comparator | Request mode | C | Five throughput ratios | Median (95% interval) |
|---|---|---:|---|---|
| Thinking-on head / plain | Off | 1 | 2.404, 2.408, 2.419, 2.420, 2.420 | 2.419× (2.404–2.420) |
| Thinking-on head / plain | Off | 32 | 1.594, 1.597, 1.629, 1.629, 1.622 | 1.622× (1.594–1.629) |
| Thinking-on head / plain | On | 1 | 3.190, 3.155, 3.169, 3.260, 3.166 | 3.169× (3.155–3.260) |
| Thinking-on head / plain | On | 32 | 2.439, 2.284, 2.378, 2.369, 2.312 | 2.369× (2.284–2.439) |
| Thinking-off head / thinking-on head | Off | 1 | 1.006, 1.015, 1.013, 1.010, 1.004 | 1.010× (1.004–1.015) |
| Thinking-off head / thinking-on head | Off | 32 | 1.032, 1.023, 0.995, 1.010, 1.004 | 1.010× (0.995–1.032) |

The 8B correctness gate used the first prompt of each slice with a 384-output-token cap, two captures per mode and deployment, and independent plain restarts. Of 40 calibrated deployment/head/depth/mode checks, 24 passed. For the thinking-on head, k=7 passed thinking-on checks in two of five deployments and thinking-off checks in one of five. At k=3 the thinking-off head passed in five of five deployments in each mode. For this head at C=32, at least one slice exceeded the 10% p95 latency allowance in each mode. [Correctness comparisons](confirmation/)

For thinking-on GSM8K, the thinking-on head raised median throughput from 173 to 817 tokens/s at C=1 and from 2,402 to 8,384 tokens/s at C=32. Median block p95 TTFT changed from 20.67 to 25.61 ms at C=1 and from 135.06 to 144.89 ms at C=32. Median block p95 TPOT improved from 5.81 to 1.36 ms and from 6.83 to 2.50 ms, respectively. The largest negative median paired sampled GSM8K accuracy delta for this head was 2.78 points at thinking-on C=32 in seed 29. The [confirmation report](confirmation/confirmation-report.json.gz) includes all six slices, absolute tokens/s and requests/s, latency distributions, final-answer completion, truncation, seed-level accuracy, acceptance by position and KV-cache measures.

At C=128 in thinking-on mode, median paired throughput on GSM8K rose 1.86× for the thinking-off head and 2.05× for the thinking-on head. On chat it rose 1.19× and 1.25×. Chat queued in all five blocks in both modes on plain and both heads. In thinking-on chat, p95 TPOT grew from 17.0 ms to 29.4 ms and 29.0 ms at the block medians, and peak KV-cache usage rose from 32.5% on plain to 40.2% and 39.9%. The C=128 cells recorded zero KV-cache preemptions. [High-load results in the confirmation report](confirmation/confirmation-report.json.gz)

**Verdict. Hold qualification of the thinking-on head at the tested settings and skip the additional specialist release.** The thinking-on head exceeded matched plain throughput in both modes at both decision loads. Each of its four operating points failed a calibrated greedy check and exceeded the 10% p95 latency allowance on at least one slice. At the declared specialist load, the thinking-off head gained 1.0% over the thinking-on head on thinking-off traffic. That missed the 10% threshold and the deployment interval included parity.

The campaign used **54.949 allocated GPU-hours** over 11 jobs, including two preempted screening attempts and a failed smoke attempt. The successful screens contributed 240 timing cells. The shareable archive also records the 21 partial screening cells from the preempted runs, which the selection excluded. [Archive receipt and Slurm accounting](confirmation/archive-receipt.json) · [Mirror checksums](confirmation/SHA256SUMS)
