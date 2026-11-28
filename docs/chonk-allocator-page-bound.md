# How many Chonk requests could compact KDA state admit?

**At k=7, three cold cache groups per request would cap initial admission at 59 of 64 offers per engine** under the reference layout below. The corresponding ceiling with four groups is 44. Taking a persistent KDA state plus compact per-token records into the same cache page saves speculative block reservations but increases the size of each physical page. The number of cache groups, their widths and the deployed allocator revision therefore determine whether the space saving starts a waiting request.

This CPU experiment uses Yu’s measured block count for each k, the Swiss vLLM Chonk cache geometry, and the merged Kimi-K3 RecoverSSM layout, evaluated at Chonk TP1 dimensions. Each offer is a cold 400-token prompt, under one attention page. The ceilings allow all available slots to be used immediately, with no cached prefix, preemption or competing request. They describe initial concurrent admission only. The live workload can hold several pages per long sequence and changed scheduling can shift which request finishes last. [November handover and measured pool ledger](chonk-admission.md) · [Machine-readable results](../results/chonk/allocator-page-bound-20261128/bound.json)

## Fixed-budget calculation per engine

| k | Reported snapshot blocks | Reported admissions | Reference snapshot → compact attention page (tokens) | Conditional compact blocks | Compact cold ceiling with 3 / 4 groups |
|---:|---:|---:|---:|---:|---:|
| 3 | 284 | 53 | 1,104 → 1,168 | 268–269 | 64 / 64 |
| 4 | 256 | 43 | 1,120 → 1,200 | 238–239 | 64 / 59 |
| 5 | 239 | 36 | 1,120 → 1,216 | 220–221 | 64 / 54–55 |
| 7 | 198 | 27 | 1,152 → 1,280 | 178–179 | 59 / 44 |

Each KDA layer holds a 28 × 128 × 128 FP32 recurrent matrix and BF16 convolution history for three 28 × 128 projections over 3+k positions. Compact recovery keeps those arrays and adds 1+k records, each with one FP32 correction and two BF16 vectors of width 28 × 128. The reference FP8 target K/V consumes 1,792 bytes per attention layer per token. Assuming 16-token kernel alignment, the allocator rounds the KDA state footprint up to the next 16-token multiple of this K/V footprint. The snapshot calculation gives 1,072 tokens at k=0 and 1,152 at k=7, consistent with the reported range. The PDF does not identify the alignment and page length for each deployment. [Chonk shape](https://github.com/swiss-ai/vllm/blob/d4d41485a1cc1aee0d906d19f41523d2fdc67463/vllm/model_executor/models/apertus2.py#L1118) · [Page alignment](https://github.com/swiss-ai/vllm/blob/d4d41485a1cc1aee0d906d19f41523d2fdc67463/vllm/platforms/interface.py#L890) · [RecoverSSM record shapes](https://github.com/vllm-project/vllm/blob/70afdedc1081d28c3eaae53bece8292298484c86/vllm/model_executor/layers/mamba/mamba_utils.py#L306)

For the uniform shared pool, the physical block count is `floor(cache_bytes / (padded_group_width × page_bytes))`. Within each row keep the available bytes, padded group width and shared-page rule fixed, with no block-count override. A measured count B means the budget lies between B and B+1 snapshot blocks. Reprice both endpoints with the compact page size. This gives a one-block-wide uncertainty interval while avoiding an assumption that all four k deployments had identical free bytes. The drafter's attention layers and padding persist. An implementation that stores records in a separate arena, unifies differently sized pages, or changes group widths requires its own sizing calculation. [Pool stride and count](https://github.com/swiss-ai/vllm/blob/d4d41485a1cc1aee0d906d19f41523d2fdc67463/vllm/v1/core/kv_cache_utils.py#L952)

One pool block is reserved as the null block. With compact recovery, each KDA group needs one cold block, as does each attention group covering the first 400 tokens. Divide the remaining blocks by the number of groups, round down, and cap at 64 offers. At k=7 three groups require 193 total blocks to start all 64 requests, leaving a gap of 14–15 blocks under these assumptions. With unchanged cache width and budget the pool's **block count falls**. Capacity can improve because a KDA group goes from 1+k reserved blocks to one. A kernel-only change that retains the old scheduler reservations cannot realize that reduction. [Null block](https://github.com/swiss-ai/vllm/blob/d4d41485a1cc1aee0d906d19f41523d2fdc67463/vllm/v1/core/block_pool.py#L188) · [Compact slot configuration](https://github.com/vllm-project/vllm/blob/70afdedc1081d28c3eaae53bece8292298484c86/vllm/model_executor/layers/mamba/abstract.py#L72)

## What the historical counts constrain

The source-verified snapshot reservation rule provides an independent check. Even with just one KDA group and one attention group, the cold ceiling at k=3/4/5/7 is 56/42/34/21. The handover gives 53/43/36/27 in the first ten seconds. At k=7 the 27 requests would require at least 243 simultaneously held blocks, versus 197 usable blocks if the reported 198 is the size of this shared physical pool. Even the 216 KDA slots alone would exceed it.

This discrepancy prevents using the compact ceilings as production forecasts. The ten-second count could differ from simultaneously resident requests, the logged block count could represent a different unit or group, or Yu’s overlay could reserve speculative state outside these code paths. To distinguish those cases, capture the deployed allocator commit, raw startup pool bytes and group specs, and one synchronized scheduler sample with running IDs, the free list and each group's physical block IDs for those requests. Capture the same fields at compact startup. Then compare when the late request is admitted and when it produces its first token. [Pinned cold admission logic](https://github.com/swiss-ai/vllm/blob/d4d41485a1cc1aee0d906d19f41523d2fdc67463/vllm/v1/core/single_type_kv_cache_manager.py#L1467)

## Reproduction

The numerical calculation uses the standard library. It creates a new result file and preserves existing outputs.

```bash
python3 experiments/chonk-admission/page_bound.py \
  results/chonk/nov09-handover/allocator.csv NEW_BOUND.json
cmp NEW_BOUND.json results/chonk/allocator-page-bound-20261128/bound.json
```

The optional CPU checker runs the named upstream shape, cache-spec and cold reservation methods on a 400-token fixture. It verifies SHA-256 for each source file before loading those methods, supplies integer and state-container fixtures in place of the GPU runtime, and checks the aligned page inequalities and requested blocks in both `none` and `align` cache modes. All sixteen (k, layout, mode) combinations passed. The Swiss shape calculator, cache-spec class, page alignment, uniform-pool implementation, null block and single-type scheduler files also have identical Git blobs at the `v0.28.0+Apertus2.2` tag (200556e6). Yu’s private overlay remains a separate input.

```bash
python3 experiments/chonk-admission/reference_check.py \
  PATH_TO_SWISS_VLLM_AT_d4d41485 PATH_TO_UPSTREAM_VLLM_AT_70afdedc NEW_BOUND.json
```
