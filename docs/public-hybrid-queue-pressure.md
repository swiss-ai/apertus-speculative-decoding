# Does compact state start a late request sooner?

The endpoint is wall-clock time until the last of 64 requests finishes on one Qwen3.5-9B engine. The designated long request arrives first in one condition and last in the other. For that request, measure its rank by server receipt time, scheduler queue time, time to enter its first forward pass, prefill completion and final completion. Also identify the actual last finisher and count retractions. Queue time is reported directly by the server. A nonstreaming client cannot establish when the first token reached the client.

## Workload and controls

- Each arm serves the same public Qwen3.5-9B checkpoint and native MTP head, BF16 weights and KV, FP32 recurrent matrices, TP1, fixed three speculative steps, rejection sampling at T=1 and top-p=1, FCFS scheduling, and a 64-request ceiling. Radix caching is off. One process owns each GH200.
- Sixty-four synthetic 1,536-token prompts use repeated text from the first eight pinned DAPO-Math-17k prompts. Each contains its own exercise ID. Sixty-three background requests generate 256 tokens apiece, and the designated long request generates 768. Each group therefore generates 16,896 tokens. A 75 ms gap separates the singleton and the other 63 dispatches. Validate the intended first/last rank at server receipt and keep both the scheduling cost and any deliberate delay visible. Each arm repeats both orders with three paired prompt rotations. The global rejection-sampling RNG can produce different continuations across arms.
- At each memory budget, compare native intermediate snapshots with compact GDN ReplaySSM. The four arms run on separate GPUs. A second allocation rotates the GPU assignments and repeats the inputs. The earlier study used short contexts with substantial spare KV capacity. [Earlier Qwen controls](public-hybrid-group-timings.md)
- SGLang reserves 65 recurrent slots including its sentinel. The snapshot window uses 12.1875 GiB of intermediate matrices. Compact uses about 0.574 GiB of records. Both arms also need persistent and convolution state. Each additional KV token costs 32 KiB for the target and 4 KiB for the MTP head. For each budget, give the arm all the KV slots that fit after its recurrent state, accounting for SGLang’s one extra KV slot. Validate the realized capacity and the actual startup allocation for both KV pools and recurrent state. These are budgets for recurrent state plus target and draft KV. Record graph, weight and device-wide memory separately. [Exact byte ledger](../experiments/public-queue-pressure/cache_budget.py)

| Recurrent and KV budget | Snapshot KV tokens | Compact KV tokens | Total input tokens offered |
|---|---:|---:|---:|
| 17 GiB | 45,186 | 383,446 | 98,304 |
| 24 GiB | 249,076 | 587,336 | 98,304 |

## Paired comparison

Within each deployment, budget, order and prompt rotation, subtract compact time from snapshot time for the designated request's scheduler wait and for the group's completion. Positive values mean compact saves time. Use the 24 GiB comparison to estimate what persists when both arms have room for the workload. The long-first groups test whether any benefit depends on admission order. Retain all repeat and deployment values. A saving in queue time can be offset by verification, prefill or decode time, or another request can become the last finisher.

This experiment isolates the memory and queueing mechanism on a public GDN target. The original Chonk test has a different KDA allocator, DSpark drafter and a 256-request node-wide round. The paper decision still requires the matched Chonk deployment, a tuned adaptive-k baseline and sampling checks. [Chonk decision packet](chonk-rollout-decision.md)
