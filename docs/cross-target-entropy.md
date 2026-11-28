# Target entropy on 896 matched prompts

All three sets have the same 896 unique (slice, prompt ID) pairs. Each target generated its own greedy continuation. The top panels weight each prompt once and plot the mean entropy in nats along that continuation. The bottom panels count generated tokens and show the cumulative share below each measured bin boundary. Token counts differ because EOS and the tokenizers differ. The right panels remove the same three language slices from all targets as a post-hoc sensitivity check. [Input hashes, counts and bin totals](../results/workload-shape/entropy-20261128/entropy.json)

![Target entropy by prompt and generated token, before and after removing three slices](../results/workload-shape/entropy-20261128/target-entropy.png)

| Target | Median prompt mean entropy, all → sensitivity | Tokens below 0.05 nats, all → sensitivity | Mean repeated 4-gram share, Swahili / Amharic / Yoruba |
|---|---:|---:|---:|
| Apertus 1.5 8B | 0.397 → 0.397 | 53.4% → 52.8% | 12% / 46% / 6% |
| Qwen3-8B | 0.340 → 0.366 | 53.1% → 49.7% | 78% / 84% / 34% |
| Qwen3-4B | 0.270 → 0.291 | 57.1% → 53.9% | 78% / 83% / 34% |

Repeated output contributes to the low-entropy tail in both Qwen runs. Across all slices the two Qwen studies report acceptance R² of 0.45–0.65 for entropy and 0.95–0.98 for target–drafter total variation depending on the head. That association describes replay on each model’s generated text. Changing target temperature, logits or confidence would change the rollout policy. [Qwen3-4B study and repetition checks](workload-distribution-shape-qwen3-4b.md) · [Qwen3-8B study](workload-distribution-shape-qwen3-8b.md)

## Fixed-target checkpoint comparison

Job 3709465 paired earlier and later EAGLE checkpoints from the same training run against Apertus 1.5 8B. The analysis checks the target revision, TP, engine settings, prompt IDs and corpus hash, client request count, and generation policy in each of 12 pairs. At k=7, C=1, temperature 0 and seed 1, mean acceptance length (including the bonus token) increased from 4.52 to 4.74 on held-out OPB, 2.49 to 2.53 on chat and 2.20 to 2.22 on summarization. The sign persisted across C=8,32,128. This tests drafter-training checkpoint sensitivity on Apertus. The RL drift test still needs stale and re-distilled Chonk heads evaluated on one frozen SFT target at T=1 with identical group seeds and mask. [All 12 pairs and checkpoint hashes](../results/workload-shape/entropy-20261128/checkpoint-sensitivity.json)

```bash
python experiments/workload-shape/entropy_overlay.py results NEW_REPORT_DIR
python experiments/workload-shape/checkpoint_sensitivity.py NEW_REPORT_DIR/checkpoint-sensitivity.json
```
