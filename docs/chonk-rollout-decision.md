# Chonk grouped rollouts · December 4 decision packet

**Decision pending.** The missing measurement is paired wall-clock time to finish the same held-out, 64-offered Chonk DAPO group with tuned compact replay plus adaptive k and with budget-feasible checkpointing. The Chonk launch, matched model revisions, group trace and production sampling mask are required to interpret that pair. Yu's reported admission cliff and the operator timings justify measuring it. They do not establish 10% end-to-end headroom.

## Admission and recovery cost

![Reported Chonk admissions and a calibrated state-only estimate](../results/chonk/admission-20261128/admission.png)

One-point calibration at k=3 predicts the other three reported snapshot admissions to within one request. Compact records leave room for 64 in the state-only estimate. Actual resident target and drafter KV, page padding and waiting/preempted counts are missing from the handover aggregates. [Memory ledger, source observations and access checks](chonk-admission.md)

![Compact versus snapshot execution time by batch, prefix and draft length](../results/chonk/kernel-study/report-20261128/recovery-cost.png)

Across two GH200 nodes, snapshots saved about 0.17 ms per k3 KDA window at batch 1 and 0.88–0.90 ms at batch 53 when one draft was accepted. The relative savings were much larger at batch 1. At k7, batch 53 and zero accepted drafts, compact recovery was faster in both runs. To translate to the proposed 10% group-time reduction, even a batch-1 tail with the measured 49% KDA time saving would need to account for at least 20% of baseline group time in eligible KDA work. At batch 53 and the same k3 prefix it would need about 61–62%. These are per-configuration necessary shares under the same schedule with free switching. Queueing, variable prefixes and model-forward overlap require group traces. [Raw samples, phase timings, hardware counters and correctness scope](kda-recovery-timings.md)

## Rollout-group times available for comparison

| Target and workload | Offered | Plain group time | k3 group time | Compact + adaptive k | Interpretation |
|---|---:|---:|---:|---:|---|
| November 9 Chonk SFT, DAPO | 64 | Absolute time unavailable | 1.7× median round speedup reported for k3 | Pending | 1.6× refers to the proxy step, which includes work outside the rollout round |
| October 15 Chonk base, GSM8K + MATH500 | 16 | 13.2 s | ≈7.8 s | Unmeasured | Earlier one-shot proxy, three draws, T=1, 1,024-token cap |
| Same October base proxy | 64 | 17.3 s | ≈11.7 s | Unmeasured | k3 speedup 1.48× |
| Same October base proxy | 256 | 22.2 s | ≈16.3 s | Unmeasured | k3 speedup 1.36× |
| Same October base proxy | 512 | 25.8 s | ≈27.4 s | Unmeasured | k3 speedup 0.94× |

October k3 seconds are inferred by dividing the reported plain medians by the rounded speedups. Keep each target, prompt source and statistic in its own row. No November absolute duration or cross-checkpoint drift statistic can be reconstructed from these numbers. [November 9 handover](https://swissai-initiative.slack.com/archives/C0C2QMYCQ5B/p1794220157116899) · [October source path and checksum](../results/chonk/nov09-handover/shared-files.txt)

### Measured public hybrid fallback

Two independent GH200 deployments ran the same 64-offer, T=1 public DAPO groups on Qwen3.5-9B, using its native MTP head at fixed k=3. The figures are median seconds to finish the last request across three prompt rotations.

| Node | Plain | Second plain | MTP snapshots | MTP compact |
|---|---:|---:|---:|---:|
| nid006730 | 1.281 | 1.309 | 1.254 | 1.223 |
| nid007105, rotated GPUs | 1.314 | 1.500 | 1.223 | 1.148 |

Compact raised configured KV capacity by 31% on both nodes. Its paired group-time change ranged from 7.4% slower to 14.4% faster than snapshots, with a median 1.5% saving. At eight greedy offers, snapshots and compact agreed on 32/48 complete sequences and the two plain controls agreed on 44/48. Qwen measures GDN at fixed k on short forced-length samples. The held-out Chonk KDA comparison against tuned adaptive replay and the Chonk sampling checks remain open. [Public workload, correctness checks, all group times and raw archives](public-hybrid-group-timings.md)

## Chonk integration and sampling gates

The reference Apertus 2 class wraps a Kimi gated delta attention layer and dispatches a dedicated `apertus2_kda_attention_core` op. Confirm the running overlay and layout before replacing its speculative path. Pin the value of `linear_attn_a_log_per_channel`: the measured compact kernel accepts one FP32 decay scale per **head**. Validate gate bound, TP head order, state dtype, orientation and convolution indexing. Connect cache sizing, pre-verify checkpoint ownership and one post-sampling commit for each accepted prefix. Preserve slot mappings across admission, preemption, reordering and CUDA-graph padding. For prefix caching, commit the correct boundary state. [Chonk reference layer](https://github.com/swiss-ai/vllm/blob/d4d41485a1cc1aee0d906d19f41523d2fdc67463/vllm/model_executor/models/apertus2.py) · [Kimi-K3 compact implementation](https://github.com/vllm-project/vllm/pull/51855)

Run the serial target through the mandatory token and every accepted draft, including zero, a partial prefix and all k. Compare recurrent and convolution state and next-token target logits at the same prefix. Compare greedy output against a same-backend repeat, including near-tie logits and first divergence. At T=1 run the matched output mask, tokenizer, seed list, top-p, top-k, stop conditions and reject/resample policy on both arms. Use repeated draws on fixed prefixes to compare the target-only and speculative next-token distributions and rollout length/reward distributions with uncertainty. These model-level gates are open.

## Offline oracle and decision rule

Freeze replay and confidence-based draft-length tuning on disjoint development groups. Price each action on the same accepted-prefix vector, active requests, prefix lengths and slot layout. Capture total critical-path step time and peak allocated bytes per GPU. In the first pass keep the tuned schedule fixed and reserve the same live requests on both paths. Price any required conversion at the boundary. Keep the cheapest path ending in each representation at a step boundary. Paths may merge only when their continuation state and allocator ownership are equivalent. Actions that change request admission, or state beyond the representation at a boundary, require their own measured schedule or a scheduler replay.

`experiments/chonk-rollout/oracle.py TRACE.jsonl NEW_RESULT.json` scores a held-out group per input line. Set `group`, `repeat`, `drafter` (matched or stale), `split="held-out"`, `baseline="tuned-replay-adaptive-k"`, `correctness_passed`, `budget_bytes` per rank and `outside_steps_ms`. Set `outside_steps_ms` to the measured group makespan less its non-overlapping timed intervals and `outside_peak_bytes` to the common per-rank peaks during that remaining time. These intervals must have the same costs and occupancy regardless of which path reaches them. Enter separate transition prices where that assumption fails. Each item in `steps` has aligned `draft_lengths` and eventual `accepted_drafts` vectors and a `prices` map keyed first by the incoming representation, then by the outgoing representation (`replay` or `snapshot`). Each measured transition contains `wall_ms` including conversion and `peak_bytes` per rank including temporary overlap. Omit unavailable transitions. The initial state is replay-compatible. Dynamic programming picks the fastest feasible path using future acceptance and prices. The output retains baseline and oracle group times, rank peaks and the range of paired savings across repeats for each group and drafter. This bounds the choices supplied on that schedule. It cannot bound a different admission policy.

Report matched and stale heads separately on the same target. Advance to an online policy only if the held-out evidence supports at least 10% less group time than tuned replay with adaptive k, beyond between-run variation and with passing correctness gates. Compare plain, snapshots, fixed replay, adaptive-k replay and the online policy at identical memory. The December 18 submission decision needs measured online gains and the incremental state-policy ablation. Conditional on that result, replicate on a second public hybrid, then separate live RL-step improvements from proxy improvements. OpenReview recommends account creation by December 31. Submissions open January 8, with the abstract due January 14 and the paper January 22, Anywhere on Earth. [ICML dates](https://icml.cc/Conferences/2027/Dates)

## Other meeting commitments

- The completed headline study now lists effective settings and realized KV capacities for all four arms and sixteen deployments. [Full configuration table](dspark-e10-k-headline.md#effective-configuration-by-arm)
- The P/D study now has three request-level CDFs, 63 verified source logs on durable storage, and a fixed-length, resident-KV protocol. [P/D follow-up](pd-decode-compute-bound.md#request-latency-distributions)
- The three target distributions share all 896 prompt IDs. The sensitivity analysis quantifies repetition, and an existing fixed-target EAGLE epoch comparison isolates an earlier/later drafter change. [Entropy overlay and checkpoint results](cross-target-entropy.md)

### Expert offloading

Chonk routes each token to eight of 256 experts and has a shared expert. As a rollout drains, record how many distinct experts receive tokens, tokens per expert, cache residency and the critical-path time in routing, expert GEMMs and weight transfers. AdaOffload's relevant choice for a missing expert is whether to execute it on the CPU or fetch its weights for GPU execution. Both operations contend for host bandwidth. Its heterogeneous tensor parallelism also tunes host sharding to NUMA and the expert shape. Long prefills can amortize fetching a whole layer. Small decode batches can leave too little work per fetched expert. The paper profiles these choices on PCIe systems. Price them on Clariden's Grace–Hopper links, host topology and Chonk's expert layout if the production profile shows expert memory or execution limits group time. The isolated KDA traces contain no experts. Offload implementation stays deferred. [AdaOffload §§3.2–3.4](https://arxiv.org/html/2611.10219v1#S3)
