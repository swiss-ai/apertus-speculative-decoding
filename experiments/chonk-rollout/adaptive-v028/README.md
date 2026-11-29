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
