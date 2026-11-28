# Does compact state start a late request sooner?

The endpoint is wall-clock time until the last of 64 requests finishes on one Qwen3.5-9B engine. The designated long request arrives first in one condition and last in the other. For that request, measure its rank by server receipt time, scheduler queue time, time to enter its first forward pass, prefill completion and final completion. Also identify the actual last finisher and count retractions. Queue time is reported directly by the server. A nonstreaming client cannot establish when the first token reached the client.

## Measured results

Both four-GPU Clariden deployments completed. Across 48 groups, all 3,072 requests returned the required token count. The designated request was received first or last as intended in every group. Neither server reported a retraction in any arm. All values below are medians across six matched groups per condition (three prompt rotations on each node). The last column takes the snapshot-to-compact percentage change within each pair before computing its median.

| Cache budget | Long request arrives | Requests started before first completion, snapshot / compact | Long request scheduler wait, snapshot / compact | Group time, snapshot / compact | Paired group time saved |
|---|---|---:|---:|---:|---:|
| 17 GiB | Last | 25 / 63 | 4.80 / 3.98 s | 7.34 / 6.34 s | 13.4% |
| 17 GiB | First | 25 / 63 | <0.001 / <0.001 s | 6.29 / 5.77 s | 7.9% |
| 24 GiB | Last | 63 / 63 | 4.25 / 3.94 s | 6.70 / 6.29 s | 5.2% |
| 24 GiB | First | 63 / 63 | <0.001 / <0.001 s | 6.18 / 5.86 s | 4.6% |

At 17 GiB the snapshot pool held 45,186 KV tokens. Twenty-five background requests need 44,800 tokens at their full output caps. Twenty-six need 46,592. On the first node the snapshot scheduler logged 25 running and 39 waiting, consistent with that budget. At 17 GiB with the long request last, compact saved a paired median of 0.89 s in its scheduler queue and 0.99 s in group time. Paired group savings ranged from 10.4% to 15.2%; the two node medians were 13.5% and 13.3%. The designated request finished last in every long-last group at both budgets. Even at 24 GiB it waited nearly four seconds with compact state, and the measured overlap stopped at 63. One high-budget compact server logged 58 running requests, followed by a prefill of five sequences totaling 6,656 tokens, then 63 running and one queued at about 17% KV usage. A continuing 512-token chunk plus four full 1,536-token prompts accounts for that prefill. The pinned SGLang scheduler includes a continuing chunk in its prefill list and compares the list length with available request rows (`sglang/srt/managers/scheduler.py`, methods `get_num_allocatable_reqs` and `_get_new_batch_prefill_raw`). That guard is consistent with one request waiting despite spare KV. The logs omit the per-request rejection reason.

The larger memory budget and the long-first placement both reduce the observed advantage. For each prompt rotation, subtract the long-first time saving from the long-last saving and compare that difference at 17 versus 24 GiB. The extra group-time saving associated with memory pressure and arriving last was positive in all six pairs, with a median of 0.49 s (range 0.19–0.72 s). Rejection sampling uses a global RNG, so changes in batch execution can change acceptance on identical prompts and output lengths. The measured contrast includes that variation. [Per-request outcomes, paired contrasts and raw archives](../results/public-hybrid/queue-pressure-20261128)

Startup logs confirmed the planned KV capacities and accounted for target KV, MTP KV, recurrent matrices, convolution history and replay buffers within the rounding of the component logs. On the 17 GiB arms, reported target weights were 17.62 GiB and CUDA graph allocations were 3.06–3.09 GiB. Device-wide peak samples during the workload were 40.3–40.6 GiB for the low-budget GPUs and 47.6–47.7 GiB for the high-budget GPUs. [Allocation records and checksums](../results/public-hybrid/queue-pressure-20261128/SHA256SUMS)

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


## Reproduction

The executed source is commit `978eb019` on `experiment/public-hybrid-queue-pressure`. The archives contain the exact launchers, model/image/tokenizer hashes, public source and tokenized prompts, per-request outputs, before/after metrics, server logs, device memory samples, and Slurm allocation. To reproduce the analysis, extract the two job archives under the same directory and run these commands from the repository root.

```bash
python3 experiments/public-queue-pressure/summarize.py PATH_TO_RUNS/run-4060288
python3 experiments/public-queue-pressure/summarize.py PATH_TO_RUNS/run-4060290
```

To repeat the launches, recover the pinned public `prompts.json` with the [existing extractor](../experiments/public-hybrid-recovery/prompts.py) and use the two GPU rotations on the experiment branch.

```bash
bash experiments/public-hybrid-recovery/submit.sh prompts.json
GDN_ROTATE=1 bash experiments/public-hybrid-recovery/submit.sh prompts.json
```
