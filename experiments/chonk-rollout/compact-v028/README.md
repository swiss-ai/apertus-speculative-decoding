# Fixed-depth Chonk KDA on vLLM 0.28

This overlay compares snapshots and compact replay for Chonk v0.2 with its full-set DSpark drafter at k=3, using the same Triton KDA prefill, trained Chonk projections, output gate and norm. The head-wise trained FP32 decay and bounded gate are required. Use BF16 compute, FP32 recurrent state, PP1 / TP1 per engine, V2, and prefix caching off. Keep the measured KV + recurrent pool budget equal across the two deployments.

Yu’s archived Apertus model adds the EAGLE auxiliary hidden-state taps required by his DSpark drafter to the published fork revision. The builder requires the archived model SHA-256 `dd2dca527ec79924fb1daeaa73eca032c6c1412fa4cd9f9956f645ad70f313a0` and retains those taps. The other nine Swiss overlay files match the fork.

The first patch is the runtime portion of upstream RecoverSSM, applied to stock v0.28.0. The second patch opts in Chonk with the existing Kimi K3 metadata builder and KDA forward. It preserves the Chonk constructor, custom torch.compile splitting operation, router and checkpoint mapping. The matched snapshot setting uses the same backend as compact. A normal Chonk launch retains the historical execution path. [Upstream RecoverSSM change](https://github.com/vllm-project/vllm/commit/70afdedc1081d28c3eaae53bece8292298484c86) · [Chonk overlay revision](https://github.com/swiss-ai/vllm/commit/8699dd133b7371ad9fdf012a82f61e1b545e0e2b)

Run this inside the v0.28 image with a fresh output and an isolated per-deployment `SPEC` using Yu's overlay script.

```bash
set -eu
work=experiments/chonk-rollout/compact-v028
stock=$(python3 -c 'import pathlib,vllm; print(pathlib.Path(vllm.__file__).parent)')
python3 "$work/prepare_overlay.py" "$stock" "$YU_OVERLAY" "$NEW_OVERLAY"
export OV="$NEW_OVERLAY" SPEC="$NEW_SPEC" VLLM_USE_V2_MODEL_RUNNER=1
mkdir -p "$SPEC"
source "$YU_LAUNCH/apertus2_overlay.sh"
python3 "$work/check_layout.py" "$TARGET/config.json"
```

The builder checks every source and previously absent destination, applies both patches without offsets that change the final bytes, and checksums 23 modules. Preserve the resulting `SHA256SUMS`, `sources.json`, both patches, the image digest, and the startup logs. The cache prepass must agree with the per-layer spec. At TP1, k=3, the snapshot spec has two tensors and three speculative blocks. The compact spec has zero speculative blocks and appends an FP32 correction of shape (28, 4, 128) and BF16 key/gate records of shape (28, 4, 256). The common FP32 recurrent matrix is (28, 128, 128), and the convolution state has 10,752 channels and width six. Measure the realized shared pages and admitted requests independently.

For both fixed-k server commands, use `--additional-config '{"chonk_kda_matched_core":true}' --mamba-backend triton --no-enable-prefix-caching` and the same three-token DSpark config. Add `--use-replayssm` on the compact deployment. Check the startup log for `Chonk matched KDA: snapshot` or `Chonk matched KDA: recover`. The original V2 batch metadata maps request rows and proposal offsets. After rejection sampling, the backported V2 hook commits the accepted state once for each KDA group. Keep zero, partial and full accepted-prefix coverage in correctness records.

## Greedy smoke on each live server

Run the following at each dedicated endpoint with `ARM` set to `plain`, `snapshot` or `recover`. The serial plain server uses its ordinary configuration. Keep capture directories on the cluster. Run the smoke before any other traffic, or wait for the previous metrics flush first.

```bash
python3 "$work/greedy_smoke.py" capture --base-url http://127.0.0.1:8000 --model chonk \
  --target "$TARGET" --prompts "$HIGH" --round 6 --arm "$ARM" --output "$NEW_CAPTURE"
python3 "$work/greedy_smoke.py" compare --plain "$PLAIN" --snapshot "$SNAPSHOT" \
  --recover "$RECOVER" --output "$NEW_REPORT"
```

The comparison reports both repeats across 16 identical prompts, first divergences, top alternatives at a disagreement, and maximum selected-token log-probability shifts on shared prefixes. Omitting `--plain` compares compact against the snapshot reference for the immediate two-deployment smoke. For a serial-target claim, include plain. The prefix histogram counts accepted draft tokens per step. Shorter terminal proposals can contribute partial lengths; the report records whether all proposals contained three draft tokens. This bounded greedy check and aggregate histogram complement state/logit recovery checks for selected prefixes and full masked T=1 evaluation.
