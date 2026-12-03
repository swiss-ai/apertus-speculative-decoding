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
