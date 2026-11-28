# Why Chonk’s November 9 rollout requests queued

Yu’s one-node vLLM proxy submitted **256 requests per DAPO round**. Sixteen prompts each had sixteen samples, submitted in prompt order. Four data-parallel engines each received 64 requests. The final response on the node determined the round time. The slowest of eight rounds determined the proxy generation step. The four GH200 GPUs served the BF16 Chonk v0.1 SFT export at `iter_0019374` with TP1 × DP4 × EP4. The matched DSpark checkpoint was re-distilled on that export. The client used T=1, top-p=1 and a 16,384-token limit. [November 9 report, §§2–4](https://swissai-initiative.slack.com/archives/C0C2QMYCQ5B/p1794220157116899) · [Run settings and source digest](../results/chonk/nov09-handover/handover.json)

![First-window admissions per engine and last-finisher waits on the node](../results/chonk/admission-handover-20261128/admission.png)

## Shared cache blocks explain the admission cliff

vLLM 0.28 used one hybrid block pool. It sized each attention page to hold a recurrent-state page, producing attention page lengths of 1,072–1,152 tokens. Even a new 400-token request needed a block for each KV group. The drafter added another group, with four padding layers and up to 36.36% padding waste in that group according to the startup log. At the same 15.7 GiB pool budget, plain had 673 blocks and k=3 had 284. Plain used 24% of its pool in the first interval. The reported running and waiting counts cover the first ten seconds of each round. [Allocator table](../results/chonk/nov09-handover/allocator.csv)

| Arm | Blocks per engine | Running / waiting per engine | Blocks per admitted request | Requests waiting >5 s per node-round | Last finisher’s wait in slowest round |
|---|---:|---:|---:|---:|---:|
| Plain | 673 | 64 / 0 | Unreported | 0 | <1 s |
| k=3 | 284 | 53 / 11 | 5.3 | 44 | 47 s Nov 7, 86 s Nov 8 |
| k=4 | 256 | 43 / 21 | 5.9 | 86–87 | 96 s |
| k=5 | 239 | 36 / 28 | 6.6 | 108–112 | 80–123 s |
| k=7 | 198 | 27 / 37 | 7.3 | 148 | 178–231 s |

Dividing pool size by the reported blocks per admitted request gives 53.6, 43.4, 36.2 and 27.1 requests. This describes utilization in those same measured windows. The denominator already depends on which requests were admitted. Predicting how many fit with compact recovery requires measuring how it changes the padded page size, block count and blocks reserved per request in this allocator. [Calculated ratios](../results/chonk/admission-handover-20261128/summary.json)

Queue delay determined which long response finished last. The client submitted one request per sample, so first-come-first-served admission placed the final prompts in the queue. At k=7, 148 of 256 requests waited over five seconds. With prefix caching on, the matched drafter at k=3 took 212 s for the median round and 263 s for the slowest, versus 359 s and 428 s for plain with BF16 KV. The matched drafter used FP8 KV. The corresponding plain FP8 control took 370 s and 407 s on rounds 1–7, with the first-batch JIT round excluded. This experiment timed generation only. [Full round-time table](../results/chonk/nov09-handover/rounds.csv)

Disabling prefix caching left the initial admission counts unchanged and reduced k=3 preemptions from 708 to 279 per eight rounds. The median improved to 197 s, while the slowest round took 285 s on the second day. Its final request waited 86 s, versus 47 s on the first day. The two days changed prefix caching as well as deployment and sampled completions. The 22 s difference between their slowest rounds cannot isolate the effect of that flag. [November 9 report, §§3–4](https://swissai-initiative.slack.com/archives/C0C2QMYCQ5B/p1794220157116899)

## Historical unpadded-state estimate

Before the allocator table was available, a calculation fitted an effective 11.54 GiB state budget to the 53 admissions at k=3. At k=4,5,7 it yielded 42, 35 and 26. With all of that fitted budget available to compact records the model fits 64 at each k. This estimate omits resident target and drafter KV and group padding. Its close fit describes the downward trend. The observed 15.7 GiB shared pool and page geometry above supply the evidence for the allocator mechanism. [Original fit and inputs](../results/chonk/admission-20261128/admission.json) · [Historical plot](../results/chonk/admission-20261128/admission.png)

| TP1 state component | Unpadded footprint per request |
|---|---|
| Persistent KDA | 31 layers × 28 heads × 128 × 128 × 4 B = 54.25 MiB |
| Persistent short convolution | Three history positions × three BF16 projections = 1.91 MiB, bringing the total to 56.16 MiB |
| Extra full snapshots | k × 54.25 MiB, assuming k+1 matrix slots including the persistent state |
| Compact recovery records | (k+1) × 0.848 MiB for FP32 correction and BF16 key/gate |
| Extra convolution history in either arm | k × 0.636 MiB |
| Target attention KV | 11 GQA layers × 7 heads × 128 × K/V = 39,424 B per resident token at BF16 or 19,712 B at FP8, before padding and scales |
| Drafter KV | October head geometry gives 17,920 B per resident token at BF16 before window eviction. Confirm the effective dtype and geometry in the matched deployment. |

The recovery-record size above uses the vLLM Kimi-K3 layout. The Chonk integration needs its actual persistent reservations, group padding, window slots and FP8 cache metadata. [Pinned sizing source](https://github.com/swiss-ai/hfconverter/blob/14cb47cb/examples/apertus2-chonk-hf-reference/config.json) · [Compact record layout](https://github.com/vllm-project/vllm/pull/51855)

## Reproduction and next measurement

Regenerate the measured admission plot and its arithmetic from the source tables in a fresh output directory. The source manifest identifies the Slack file, its SHA-256, the report sections and the units. Counts transcribed from the report are aggregate observations. The appendix names the original request, engine and client logs.

```bash
MPLBACKEND=Agg python experiments/chonk-admission/handover.py \
  results/chonk/nov09-handover NEW_HANDOVER_REPORT_DIR
# Historical calculation with the sizing checkout at 14a41a9777e7d6d89c2b4219b5408d6e558f2d29
PYTHONPATH=../apertus2-hw-sizing python experiments/chonk-admission/estimate.py \
  results/chonk/nov09-handover/reported.csv NEW_STATE_ESTIMATE_DIR
```

Yu’s report names the matched export and checkpoint, raw run directory, client and launcher. A reproducible paired test still needs readable files, hashes for the weights and deployed overlay, and confirmation of the output-token mask actually applied. The earlier access check covers the shared October files and Yu’s scratch paths. [Named inputs and source digest](../results/chonk/nov09-handover/handover.json) · [Earlier access check](../results/chonk/nov09-handover/shared-files.txt) · [November 23 mask discussion](https://swissai-initiative.slack.com/archives/C0C2QMYCQ5B/p1795466723916629)

For the fixed-offer comparison, replay the same 256-request rounds with the original prompt order, four-engine routing, sample settings and memory budget. Record each engine’s block geometry, allocations, first-window running/waiting counts and preemptions. Preserve request arrival, admission, first token, last token and prompt-group membership. Compare time to the last response and its time spent waiting versus generating. Keep the paired fixed-admitted-batch experiment for verification cost. Test whether FP8 experts already clear the queue before attributing this BF16-expert bottleneck to Davit’s production deployment.
