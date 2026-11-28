# What the November 9 Chonk admission counts constrain

Yu reported 53, 43, 36 and 27 admissions out of 64 offers at k=3,4,5,7 on his one-node DAPO proxy. The k3 re-distilled drafter gave a 1.7× median rollout-round speedup and a 1.6× proxy-step speedup. These are handover aggregates. The plain count, absolute group times, per-rank allocation, queue trace, preemption count, sampling mask and November target/drafter hashes are still unknown. [November 9 handover](https://swissai-initiative.slack.com/archives/C0C2QMYCQ5B/p1794220157116899) · [Transcribed counts](../results/chonk/nov09-handover/reported.csv)

![Handover admissions against a calibrated unpadded-state model](../results/chonk/admission-20261128/admission.png)

Using only k3 to set an effective state budget predicts 42, 35 and 26 admissions at the other draft lengths, one below each reported value. The model uses the midpoint of the budget interval compatible with 53 admissions. Its 11.54 GiB is a fitted scale for the reported counts. The counters' physical scope and the DP/EP layout of the November launch still need confirmation. With the model's entire budget available to compact state, all 64 offers fit at each k. This is conditional capacity. Resident KV, allocator padding, per-rank fragmentation or another scheduler limit can reduce it. [Calculated bytes and counts](../results/chonk/admission-20261128/admission.json)

| Component at TP1 | Unpadded footprint per request |
|---|---|
| Persistent KDA | 31 layers × 28 heads × 128 × 128 × 4 B = 54.25 MiB |
| Persistent short convolution | Three history positions × three BF16 projections = 1.91 MiB, bringing the total to 56.16 MiB |
| Extra full snapshots | k × 54.25 MiB, assuming k+1 matrix slots including the persistent state |
| Compact recovery records | (k+1) × 0.848 MiB for FP32 correction and BF16 key/gate |
| Extra convolution history in either arm | k × 0.636 MiB |
| Target attention KV | 11 GQA layers × 7 heads × 128 × K/V × BF16 = 39,424 B per resident token |
| Drafter KV | October head geometry gives 17,920 B per resident token before window eviction. Recheck geometry on the matched head. |
| Allocator and group padding | Use actual page sizes, allocated and used blocks per rank, plus other persistent reservations from the November build |

The default fit sets the last three components to zero to isolate the state slope. Supply their measured values and an independently observed per-rank budget for a capacity prediction. Short-convolution overlap, cache slot reuse and page alignment must match the build being compared. [Pinned sizing source](https://github.com/swiss-ai/hfconverter/blob/14cb47cb/examples/apertus2-chonk-hf-reference/config.json) · [Compact record layout](https://github.com/vllm-project/vllm/pull/51855)

## Reproduction and access

```bash
# sizing checkout at 14a41a9777e7d6d89c2b4219b5408d6e558f2d29
PYTHONPATH=../apertus2-hw-sizing python experiments/chonk-admission/estimate.py \
  results/chonk/nov09-handover/reported.csv NEW_REPORT_DIR
```

The shared October base-head config identifies a five-layer OPB drafter trained on the long-context base export. Its weights are owner-readable only. The shared October 25 tool-use SFT directory and its README are visible, but its model config is unreadable. Neither artifact identifies the November 9 matched pair. Yu’s referenced scratch runs and overlay directory also deny access. The later v0.2 result needs its own run identity. [Verified paths and hashes](../results/chonk/nov09-handover/shared-files.txt)

For the paired sweep, restore the target, matched and stale drafter, image, overlay, DAPO group members and prompt IDs, seed, stop criteria, tokenizer/template and output-token mask from the November launch. Capture plain and k=3,4,5,7 with the same 64 offers and per-GPU memory budget. For each engine sample running, waiting, swapped/preempted and completion timestamps against the memory ledger above. Retain the group membership through the final completion and report the maximum request completion time minus the group's submission time. A median of individual request latencies cannot recover that outcome.
