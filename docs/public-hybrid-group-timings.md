# Qwen3.5-9B grouped rollouts on Clariden

This public workload exercises a full hybrid target as a fallback for the access-limited Chonk run. Qwen3.5 uses gated delta networks (GDN) and its own multi-token prediction head. The Chonk study uses KDA and DSpark. Use the public timings to compare the two SGLang recovery paths on Qwen. The Chonk decision requires the matched Chonk workload.

## Group completion times

Each cell reports median seconds across the same three prompt rotations, in deployment order (4059486 / 4059508). All 1,944 requests across the two deployments returned their full token caps. [First deployment](../results/public-hybrid/qwen35-mtp-20261128/job-4059486.json) · [Rotated deployment](../results/public-hybrid/qwen35-mtp-20261128/job-4059508.json)

| Temperature | Offered | Plain | Second plain | MTP snapshots | MTP compact |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 0.200 / 0.205 | 0.201 / 0.196 | 0.117 / 0.117 | 0.116 / 0.116 |
| 0 | 8 | 0.794 / 0.777 | 0.789 / 0.790 | 0.576 / 0.444 | 0.446 / 0.447 |
| 1 | 8 | 0.796 / 0.798 | 0.805 / 0.798 | 0.429 / 0.434 | 0.417 / 0.520 |
| 1 | 64 | 1.281 / 1.314 | 1.309 / 1.500 | 1.254 / 1.223 | 1.223 / 1.148 |

At 64 offers the three paired compact time savings relative to snapshots were −2.5%, +14.4%, +0.6% on the first node and −7.4%, +11.3%, +2.4% on the second. The median of all six paired differences was +1.5%. All groups generated 5,120 tokens at that load. Across the 64-offer groups, snapshots accepted 2.01 / 2.11 drafts per verification window and compact 2.05 / 2.05. Queue waits reached 0.53 s for snapshots and 0.48 s for compact. Neither speculative arm reported a retraction. The scheduler logged up to 63 running requests in each speculative arm and 64 in both plain controls on each node. The 64-slot setting caps this comparison's ability to detect an admission gain.

### Memory and correctness

With 64 state slots, the engine allocated 3.05 GiB of persistent recurrent matrices and 0.07 GiB of convolution state in each arm. Snapshot speculation allocated 12.19 GiB of intermediate matrices. Compact allocated approximately 0.57 GiB in logged replay buffers. Both retained 0.14 GiB of intermediate convolution windows. Under the same static-memory setting, compact increased configured KV capacity from 1,240,116 to 1,629,872 tokens on the first node and from 1,240,172 to 1,630,159 on the second, about 31% each. The 200 ms device-wide samples on the second node peaked at 79.6–83.7 GiB across individual GPUs during the union of the 64-offer intervals. The archives include raw server memory accounting and the sampled resident totals. [Checksums and run artifacts](../results/public-hybrid/qwen35-mtp-20261128)

Greedy sequences agreed across all four arms for all six single-request groups. At eight offers, the two plain deployments agreed on 44/48 sequences, plain and snapshots on 38/48, plain and compact on 40/48, and snapshots and compact on 32/48. The duplicate plain arm shows that batching or numerical variation already affects this comparison. The first divergent logits were not captured, so the cause of the additional differences is unresolved.

For T=1, the 64-offer groups give 48 first-token draws per prompt per arm across the two nodes. Mean empirical total variation across the eight prompt-specific histograms was 0.055 between plain controls, 0.039 for plain versus snapshots, and 0.060 for plain versus compact. These finite-sample comparisons cover the initial draw only. Fixed output caps prevent a test of the natural rollout length distribution. The serving experiment used fixed k and priced no switching policy. [First-token counts and distances](../results/public-hybrid/qwen35-mtp-20261128/first-tokens.json)

## Workload and controls

On each node, four independent SGLang 0.5.20 servers each own one GH200. Two run the target alone. The other two use native NEXTN with three draft steps, a single branch and rejection sampling. One uses intermediate states, the other enables compact linear ReplaySSM. All use BF16 weights, FP32 recurrent state, TP1, a 2,048-token context, 80% static memory fraction, a 64-request running limit, and disabled radix caching. The four local weight shard hashes match the pinned public Qwen revision. The model's own configuration specifies FP32 recurrent state. [Qwen revision](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)

Each group uses a rotation of the first eight public DAPO training prompts. All arms use the identical tokenizer and chat template with thinking disabled. Greedy groups offer 1 and 8 requests. Sampled groups offer 8 and 64 at T=1 and top-p=1. Each group has a different prompt rotation, paired across arms. At 64 offers, the same eight prompts recur eight times. Generation ignores EOS and fixes output lengths to 32, 64, 96 and 128 tokens in rotation. This creates a reproducible drain pattern. The measured endpoint is wall time from concurrent client dispatch to the final response on loopback. Server seed is 107. SGLang's rejection sampler consumes a global RNG and disables deterministic inference, so request seeds do not pair sampled token trajectories. The two plain deployments give a same-backend control for greedy agreement and variation. Each arm occupied one GPU per deployment. The second allocation repeated all three prompt rotations on a different node and rotated the GPU assignments by two positions.

## Reproduction

Download the pinned DAPO parquet, then run the extractor and submit from the experiment branch on a machine with Clariden access. The extractor verifies the complete parquet digest and its serialized eight-prompt output. Each allocation creates a fresh run directory. Each deployment retains commands, resolved server settings, prompts, source and runtime hashes, request completions and token IDs, raw metric snapshots, and group timing summaries for completed cells. [Pinned public DAPO input](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/blob/65877096c24ffa7abc4e4fa5edb95cf3413a5674/data/dapo-math-17k.parquet) · [Experiment code](../experiments/public-hybrid-recovery)

```bash
uv run --no-project --with pyarrow python experiments/public-hybrid-recovery/prompts.py dapo-math-17k.parquet prompts.json
bash experiments/public-hybrid-recovery/submit.sh prompts.json
GDN_ROTATE=2 bash experiments/public-hybrid-recovery/submit.sh prompts.json
```

The first two allocations ended before measurement. The service could not create its default home cache in 4059441. In 4059462 the installed CLI required the decode-specific CUDA graph option. The raw archives include both failures, the two successful deployments, exact source commits, executed launchers, and runtime digests. To verify the archived figures, extract the two successful job archives into one directory and run the following from the repository root. [Archive manifest](../results/public-hybrid/qwen35-mtp-20261128/SHA256SUMS)

```bash
python experiments/public-hybrid-recovery/summarize.py PATH_TO_RUNS/run-4059486
python experiments/public-hybrid-recovery/summarize.py PATH_TO_RUNS/run-4059508
python experiments/public-hybrid-recovery/first_tokens.py PATH_TO_RUNS/run-4059486 PATH_TO_RUNS/run-4059508
```
