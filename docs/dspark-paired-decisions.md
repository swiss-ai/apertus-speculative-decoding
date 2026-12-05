# DSpark release and training decisions for Apertus 1.5

## Comparisons fixed before the screen

The 8B experiment asks whether one epoch-10 head can serve both request modes and whether publishing the thinking-off specialist adds measurable value. The 70B experiment asks whether the existing thinking-off head speeds up thinking-on reasoning enough to use it as trained. Training and serving in the same mode may improve draft acceptance. The benefit can change with server load.

| | 8B TP1 | 70B TP4 |
|---|---|---|
| Arms per screen block | Plain, thinking-off head at k=3 and 7, thinking-on head at k=3 and 7 | Plain, thinking-off head at k=3 and 7 |
| Pairing | Sequential engines on one GH200, rotate GPU placement across blocks | Sequential engines on one four-GH200 node |
| Screen | First 8 ordered prompts per slice, two blocks, greedy at C=1 and 32 | Same |
| Confirmation | Remaining 24 prompts per slice, five fresh blocks, greedy at C=1 and 32 | Same |
| Sampling | GSM8K and HumanEval in confirmation, temperature 0.7, top-p 0.8, top-k 20, seeds 11, 29 and 47 | Same |
| High load | GSM8K and chat in confirmation, greedy at C=128, k=3 for both heads | Same, one head |

The six slices are GSM8K, HumanEval, multi-turn, chat, summarization and German. The two sampler settings use identical ordered prompts per comparison and natural EOS. Math and code use a 4,096-token cap. The other slices use 2,048. All workloads run in both thinking modes, selected on each request using the target's native template. Each timed cell follows a render and live mode check, a drained warmup of the same shape, and whole prompt passes issuing at least twice the concurrency. Every partition of a deployment block includes its own plain comparison on the same node and GPU set.

Select k per head, request mode and concurrency using the geometric mean of the six slice throughputs across two screen blocks. Choose k=3 if its score is at least 95% of the faster score. Freeze the selections before confirmation. Keep the two 8B heads in confirmation. Splitting an allocation preserves the block number. Extra partitions add no independent observations.

## Reading the confirmation

Compute ratios within block, workload, request mode, sampler and load. Weight slices equally by taking the geometric mean of the paired throughput ratios in each block. Summarize the five block effects with the median and a 95% percentile bootstrap interval that resamples whole blocks. Report all five effects, absolute measurements, both loads and individual slice regressions. For latency, compare p95 TTFT and TPOT within each contributing slice and summarize each slice over blocks. A latency gate bounds the worst such median in the declared traffic group.

* **8B thinking-on head.** Assess against plain in each mode at each of C=1 and 32 across the six slices. A gain established in only some settings supports a scoped recommendation. Record the calibrated greedy outcome and both p95 latencies with each recommendation.
* **8B thinking-off specialist.** C=32 is the primary declared load for the incremental release decision. Use the direct, paired thinking-off-head / thinking-on-head effect on thinking-off requests across the six slices. Recommend publishing both if the median reaches 1.10× and the lower interval bound exceeds 1.00×, the serving configuration passes greedy correctness and both p95 latencies stay within 10% of the thinking-on head. Check the specialist also improves on plain. Report C=1 separately.
* **70B thinking-on reasoning.** Give GSM8K and HumanEval equal weight. Evaluate C=1 and C=32 separately against thinking-on plain. Recommend the measured operating point when its median reaches 1.10×, the lower interval bound exceeds 1.00×, calibrated greedy correctness passes, and both p95 latencies stay within 10% of plain. Report thinking-off effects and the other four slices for context.
* **Sampled quality.** Report final-answer completion, truncation and GSM8K final-answer accuracy for all three matched seeds. A decline of five percentage points or more in matched accuracy or completion triggers review for 70B. Show the matched per-seed results to make instability visible.
* **Attribution.** For any 70B shortfall, inspect the per-position acceptance, accepted tokens per proposal, plain vs speculative scheduling, preemptions and KV-cache pressure together with the equivalent thinking-off measurements. Recommend a mixed-training pilot only when low acceptance explains a repeatable shortfall. Mark ambiguous evidence inconclusive.
* **Capacity.** Report C=128 as a distinct comparison at fixed k=3, together with achieved concurrency, preemptions, KV-cache pressure and tails. Keep its results separate from the selected-k decision.

Use two greedy captures per deployment plus independently restarted plain controls, applying the calibrated tolerances in the [correctness protocol](protocol.md#greedy-correctness-gate). Record each failure against the affected arm and mode. Reject cells below 99% success, with missing usage, counter resets or inactive speculation in a speculative arm. Incomplete comparisons cannot pass a release or training gate.

## Archival

Archive shareable measurements, decisions and provenance on the respective campaign branches. Record all Slurm allocations, including failed attempts, in GPU-hours using the resources allocated by Slurm. Keep restricted inputs, gold answers and decoded captures in the original Clariden run directory. Historical runs have different design and request-mode controls and appear only as context. They contribute zero blocks to the new estimates.

Generate both grouped decision records and the side-by-side figure from the shareable confirmation reports. Pass the correctness file for every confirmation block and partition belonging to the corresponding report. Set `EIGHT_CONTROL` to the 8B controller directory that produced the final report and `EIGHT_CONFIRM` to its recorded confirmation attempt. The command checks the corpus identities and joins greedy controls to individual deployment IDs. The JSON includes block effects and reasons for each verdict.

```bash
PYTHONPATH=src python -m apertus_bench.dspark_paired_decision \
  --report-8b "$EIGHT_CONTROL"/report.json --gates-8b "$EIGHT_CONFIRM"/block-*-part-*/correctness.json \
  --report-70b "$SEVENTY"/confirmation-report.json --gates-70b "$SEVENTY"/confirm/block-*/partition-*/correctness.json \
  --out "$REPORT"
```

For the recovered Clariden campaign, `experiments/dspark-paired/finalize-after-archive.sh` waits for the 8B archive receipt and the 70B shareable archive manifest. It reads the 8B controller's accepted confirmation blocks and the 70B campaign's confirmation blocks, then writes the decisions, figure, input hashes, command, and output checksums together. Run it with the 8B recovery controller directory, 70B campaign directory, 70B shareable archive directory, and destination directory, in that order.

## December 2026 Clariden campaign

The [8B run record](../results/8b/dspark-paired-20261202/README.md) and [70B run record](../results/70b/dspark-paired/campaign-20261202/README.md) track the independent allocations, smoke checks, and interrupted attempts. After both confirmation archives finish, the finalizer writes `decisions.json`, `dspark-paired-speedup.png`, input hashes, the producing command, and output checksums to `/capstor/store/cscs/swissai/infra01/speculative-decoding/paired-dspark-comparison-20261202/results-e0de4f33e`. The parent directory contains the active log `finalizer-e0de4f33e.log` and the source archive at revision `e0de4f33ef68342e3956d7e4cd991f0e8ead998b` (tarball SHA-256 `bbce3a9eaf001288bbc820d38e745850fb6964ed918e7e0452c1e1b3a27b06f8`).
