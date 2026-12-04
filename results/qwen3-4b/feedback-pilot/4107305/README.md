# Qwen3-4B acceptance feedback did not clear the engine gate

On 32 held-out chat and code prompts, DSpark confidence alone delivered **3.217 output tokens per active request-step**. The combined policy matched it because the fit split selected zero weight on recent request history. At forced nonzero weights, the largest observed gain in this primary cell was **0.26%**. The predeclared gate required 5% after accounting for simulator error. This configuration ends at replay. [Novelty memo](../../../../docs/scheduler-novelty.md) · [Frozen protocol](../../../../experiments/qwen-feedback/README.md)

| Policy, mixed queue at C=16 | Output tokens per active request-step | Active request-steps | Batch steps including drain |
|---|---:|---:|---:|
| Uniform k=3 | 2.893 | 4,238 | 345 |
| Acceptance history | 2.986 | 4,106 | 362 |
| DSpark confidence | 3.217 | 3,812 | 339 |
| Confidence + fitted history | 3.217 | 3,812 | 339 |

All four policies completed the same 12,262 target tokens. Each batch step spent exactly three draft verification slots per active request on average, in addition to the target slot. A shorter run therefore used fewer total slots. Output per active request-step measures verification efficiency. Batch steps describe a different timing assumption. Actual throughput, p95 latency and live correctness remain unmeasured. The native confidence and fitted combined policies made identical decisions across all 21 workload, concurrency and budget cells. The experiment covers greedy Qwen3-4B with this residual update. Large MoE targets and the DScale predictor require separate experiments. [All held-out cells](comparison.json)

## What the feedback contributed

Each fit and holdout split contained 16 chat and 16 multilingual-code prompts. At the primary budget, feedback strengths 0, 0.5, 1 and 2 took 4,092, 4,094, 4,105 and 4,152 request-steps on the fit prompts. A request's history accumulated verified successes and at most one observed rejection per step. The model received no outcome from the unverified suffix. Reconstructed and archived accepted prefix lengths agreed at every one of 24,702 anchors. [Capture and replay implementation](../../../../experiments/qwen-feedback/)

A retrospective sensitivity check forced each strength on the original held-out queue. It preserved the original policy choice. For calibration, a second comparison used exactly the same 10,140 observed conditional token labels for every strength along a fixed k=3 trajectory. Lower scores indicate more accurate probability estimates on those labels.

| Forced strength | Efficiency change vs confidence | Batch steps | Binary log loss | Brier score |
|---:|---:|---:|---:|---:|
| 0 | 0.00% | 339 | 0.330772 | 0.109385 |
| 0.5 | +0.26% | 331 | 0.330857 | 0.109377 |
| 1 | −0.65% | 342 | 0.333779 | 0.110473 |
| 2 | −1.50% | 350 | 0.347709 | 0.115540 |

The weakest forced correction saved ten active request-steps. At stronger weights efficiency fell and both probability scores worsened. These are descriptive checks on the holdout. Re-selecting the strongest observed holdout result would require a fresh test set. [Diagnostic output](diagnostics.json)

![Held-out efficiency and sensitivity to feedback strength](feedback.png)

## Reproduction and accounting

Use capture/replay source `641a66293c1feaefec5224f8207c8aa7a8db3b52` and the [submitted capture job](capture-v3.sbatch) with its [environment](environment.toml) and [package versions](packages.txt). The original [pinned study settings](../../../../experiments/workload-shape/qwen3-4b.env) identify target revision `1cfa9a7208912126459214e8b04321603b3df60c` and Red Hat DSpark revision `bdffaa5f011da5a1a58ad841a1f6ced3e87f2f23`. The script verifies the model, container and input hashes at startup. The retrospective check used source `7043ef54c5c230684cabcbe2a70f0fdd0244b9f7`, Python 3.13.9 and NumPy 2.4.4. It ran on one CPU for two seconds inside existing Slurm allocation 4107356, step 0.

Capture job 4107305 completed on four GH200s in 66 seconds. The first attempt (4107257, 41 seconds) lacked the package manifest in the source archive. The next (4107289, 60 seconds) exhausted the home-directory allocation for runtime caches. The successful retry included the manifest and redirected caches to node-local storage. All three attempts cost **0.186 allocated GH200-hours**. The literature review used zero GPU jobs. [Slurm accounting](accounting.txt)

The restricted original inputs, captures, derived arrays, job logs, exact source bundles and diagnostic outputs are archived on Clariden at `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/qwen3-4b-feedback-20261204`. The SHA-256 of the archive manifest is `780f02446eb822961b8b4d08a8b8967b7ded5df1ac1bdfdfc52940d1069927c6`. [File manifest](manifest.sha256) · [Capture input hashes](input-sha256.txt) · [Derived hashes](derived-sha256.txt)
