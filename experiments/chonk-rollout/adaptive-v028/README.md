# DSpark adaptive verification on Chonk v0.2

The in-image probe found a trained BF16 Markov confidence head with weight shape `[1, 3840]` and a one-element bias. The archived full-set drafter has a training block size of eight.

vLLM 0.28 rejects native DSpark adaptive verification on the installed Chonk KDA backend. Its budget selector ranks speculative prefixes by the product of their predicted survival probabilities and chooses a global draft budget using profiled draft and verification costs. The current implementation distributes that budget evenly across CPU metadata and reallocates it using the actual per-request confidences on the GPU. The KDA backend builds recurrent-state metadata from CPU request boundaries and rejects differing GPU boundaries. Its graph builder supports uniform batches, while the policy also requires full variable-length graph support. The eligibility error occurs before profiling, so this run produced zero adaptive policy timing points and zero routed or verified prefixes under that policy.

The independent batch-size depth schedule also disables itself when `data_parallel_size > 1`. Its pinned configuration warning cites divergent per-rank speculation depths and collective deadlocks. A compatible implementation would need matching request offsets for the host and GPU, graph dispatch for the resulting shapes, coordinated participation by all four EP ranks, and counters derived from actual verified depths. Testing would need to include partial acceptance and restored KDA and convolution state at every implemented depth.

## Reproduction

Use the same pinned v0.28 image as the matched replay run, the v0.2 checkpoint and full-set DSpark head, and the package produced by the compact overlay builder. This check reads tensor headers and calls the real V2 initialization gate. It runs on one CPU core. Set `PATCHED_PACKAGE_PARENT` to the directory containing the deployed shadow `vllm/` package.

```bash
export PYTHONPATH="$PATCHED_PACKAGE_PARENT"
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES=
export FLASHINFER_WORKSPACE_BASE="$SCRATCH_CACHE" VLLM_CACHE_ROOT="$SCRATCH_CACHE/vllm"
python3 experiments/chonk-rollout/adaptive-v028/eligibility.py \
  --target "$TARGET" --head "$DRAFTER" --output "$NEW_RESULT"
```

The recorded result includes the native exception, capability flags, actual source digests, model configuration hashes and checkpoint tensor shapes. The archived copy omits machine-specific source path prefixes. [Recorded eligibility](native-eligibility.json)

## Fixed-depth fallback

The fallback compares three static deployments at k = 2, 1 and 3, in that order, on one four-GH200 allocation. Each uses the same compact backend, full-set drafter, DP4/EP4 layout, fixed 16 GiB per-rank cache pool and 16,384-position model limit. Each passes a 16-prompt greedy smoke before two 256-offer masked round-6 samples with equal request seeds. All three deployments explicitly disable adaptive verification. This measures the dependence of throughput, capacity and tail latency on static depth. The held-out round stays outside this sweep.

```bash
CHONK_PAIR=depth bash experiments/chonk-rollout/masked/submit.sh "$PINNED_EDF" "$IMAGE_STAGE_JOB"
```

The overlay exports the scheduler's existing per-position counts of offered draft tokens after invalid-slot removal. The client records those counters separately from accepted-prefix counts and requires both sums to agree with the existing vLLM totals. Each greedy smoke and measured cell preserves `depth.json` with the observed depth histograms, including zero-depth events when reported by the scheduler. With static verification, these scheduler slots correspond to target verification positions. The confidence policy is inactive and produces no profiling curves in this sweep.

### Development-round results

Allocation 4065785 completed all six cells on one node. Every cell used the same 256 request identities, token caps and seeds. All 1,536 measured requests completed, returned server timing and emitted zero forbidden token IDs. Each cell passed its positive mask control. [Aggregate and source hashes](static-depth-4065785.json)

| Fixed draft depth | Advertised token capacity per rank | Output tokens/s, repeats 1 and 2 | Round seconds, repeats 1 and 2 | Request p99 seconds, repeats 1 and 2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 418,273 | 7,408 / 7,495 | 320.60 / 319.35 | 319.95 / 319.00 |
| 2 | 406,467 | 7,968 / 8,111 | 300.52 / 295.42 | 297.97 / 292.69 |
| 3 | 395,384 | 8,417 / 8,680 | 278.24 / 277.03 | 269.71 / 275.19 |

Pooling each depth's output tokens and elapsed seconds across its two repeats gives 7,451, 8,039 and 8,548 tokens/s at depths one, two and three. Depth three produced 6.3% more output tokens per second than depth two and 14.7% more than depth one on this development round. The per-cell p99 scheduler queue time was below 0.1 ms for all six cells. The counts below the configured depth were 0 of 2,767,054 verification events at k=1, 59 of 2,149,490 at k=2 and 113 of 1,857,012 at k=3. Sampled output lengths varied across deployments. Two repeats on a single development round constrain the scope of these observations.

The restricted run directory contains the request streams, Prometheus snapshots and deployment provenance. Transfer-node job 4066083 regenerated the aggregate using Python 3.12.11. The archived aggregate's SHA-256 is `81717b2345736a2ce63152a558680930a8515cd0d408f2bd4e9a57361dea8fed`.

```bash
python3 experiments/chonk-rollout/adaptive-v028/reduce_static.py "$RUN" "$NEW_AGGREGATE"
```
