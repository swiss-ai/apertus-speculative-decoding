# Exploratory accepted-length prediction on the archived Qwen replay

Adding prefix statistics lowered held-out Brier loss for both neural architectures on both models. The 64-unit GRU with prefix statistics had the lowest Brier loss among the learned neural variants. The confidence baselines had the lowest overall Brier loss, and plain draft confidence had the lowest rounded-count MAE on both models.

| Model | Held-out steps | Archived DScale Brier | Refit DScale Brier | With statistics | GRU Brier | With statistics | Plain confidence Brier | Calibrated confidence Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | 1,212 | 0.11389 | 0.11084 | 0.10437 | 0.09430 | 0.08911 | **0.07677** | 0.07712 |
| Qwen3-8B | 1,323 | 0.10959 | 0.10851 | 0.10017 | 0.09334 | 0.08922 | 0.08098 | **0.07800** |

The experiment tested the original DScale MLP and a shared 64-unit GRU, each with the base features and with the running mean and minimum of top-1 confidence, running mean entropy, and the generated-token offset. All variants used 20 epochs of AdamW with learning rate 0.001 and batch size 128, using seeds 20261204–20261206. Ensembles averaged the three seeds' depth probabilities. The baselines used the top-1 probability product, a fit-only pooled isotonic calibration of its log, and fit-only empirical prefix survival.

The four folds contained distinct prompts stratified by workload. Selection minimized pooled out-of-fold Brier loss across all 15 depths after applying a cumulative minimum. Plain confidence won on 4B with Brier loss 0.07426. Calibrated confidence won on 8B with 0.07437. The original checkpoint was evaluated on the held-out prompts. Every original fit prompt had contributed to that checkpoint, so it was ineligible in this cross-validation. The final exploratory checkpoint fits reused the original fit prompts and were evaluated on the original held-out prompts. The [4B summary](4b/summary.json) and [8B summary](8b/summary.json) include per-seed results, exact accepted-length accuracy, rounded-count MAE, calibration by depth, and the verifier-stable subset.

Clariden xfer job 4151794 completed in 145 seconds with four CPU cores and zero GPUs. Launch 4151777 stopped before fitting after one second because it used an ARM binary on an x86 node. Both attempts used an allocated total of 584 CPU-seconds. The [archive receipt](archive-receipt.sha256) records the protected CAPSTOR manifest for the source, commands, software, fit histories, checkpoints, OOF predictions, held-out predictions, and accounting. The archived [replay protocol](../../../experiments/dscale/README.md) identifies the original model heads and feature projections.
