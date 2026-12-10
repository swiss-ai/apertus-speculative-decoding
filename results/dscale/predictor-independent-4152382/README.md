# Independent development fits for accepted-length prediction

| Model | Development OOF steps | Final fit steps | Frozen candidate | OOF Brier |
|---|---:|---:|---|---:|
| Qwen3-4B | 3,283 | 4,783 | Plain confidence | 0.07710 |
| Qwen3-8B | 3,006 | 4,576 | Calibrated confidence | 0.07931 |

The four prompt-grouped folds were stratified by workload. Each held-out fold contained eight fresh development prompt IDs per workload. Its fit used the other 24 fresh development prompt IDs and the original 16 fit prompt IDs per workload. The final refit used all 32 development prompt IDs and the original 16 fit prompt IDs per workload.

Selection used the mean squared error of coherent reach probabilities across all 15 depths and eligible development request-steps. The four neural variants used the arithmetic mean of three independently seeded fits and the same training [recipe as the exploratory comparison](../predictor-exploratory-4151794/README.md). The archived checkpoint was an eligible baseline on independent development prompts. Both selections and final checkpoint hashes were fixed before confirmation evaluation.

Clariden job 4152382 ran for 387 seconds on four CPU cores, using 1,548 allocated CPU-seconds and zero GPUs. The [archive receipt](archive-receipt.sha256) identifies the protected source, commands, input hashes, fold membership, fit histories, checkpoints, OOF scores, and accounting. The original archive manifest hash was `624e6e76b905778c2c032d13461fdd8b9a91b60fcc2b4d3fe5d0e446e3a14d96`. The development capture manifest hash was `b3cc76aa28c4512afb21ba7da8de798cdac03c15266ccd6a9da4ae8cedfba884`.

The [4B summary](4b/summary.json) and [8B summary](8b/summary.json) report each method and seed across both workloads, with separate verifier-stable results.
