# DScale predictor and verification budget

This independent trace replication freezes the following choices before the first GPU collection. The target is the prompt-disjoint accepted-length regression and the single-step allocation comparison in Figure 10. The offline experiment uses the pinned z-lab 16-slot DFlash release on each Qwen3 target. Both published modeling files have SHA256 `d2b61a1fa5d469830c2285b552d75773274943fae5ac66dc2713beddea338528`. Their original forward, target-layer selection, target embeddings, vocabulary head, and per-step KV cropping execute in BF16 with Transformers 4.57.3. We run the drafter with eager attention and the target with SDPA. [DScale paper](https://arxiv.org/html/2609.37532v1)

- Use the archived thinking-off, greedy vLLM trajectories from jobs 4052179 and 4052231. Each target has 32 GSM8K and 32 HumanEval prompts, up to 512 generated tokens. Verify each rendered prompt digest and count HF target argmax agreement across every recorded generated token. Retain each full-width step on the logged path, advance by its accepted prefix plus one, and stop when fewer than 15 successors remain. The archive stores the complete raw labels and feature vectors on Clariden. Count contributing prompts by split and slice. As a sensitivity check keep only held-out steps for which the HF target independently reproduces both the archived anchor and all 15 archived successors under teacher forcing. Rebuild cohorts with the same admission rule and apply the same frozen predictor.
- Per target, train one predictor across both workloads. Sort prompt-token SHA256s within each workload. Use alternating entries (even index for training, odd for holdout) and verify global disjointness. Group each workload's streams by split in digest order, with up to eight concurrent requests. Start a waiting request on the next step after a stream ends, then drain. Use the actual live count for every row's 25-dimensional context. Every allocation cohort has distinct prompts. Compare policies counterfactually at the same logged steps.
- Use the paper's 270 confidence features, 960 projected normalized draft states, 480 projected centered vocabulary logits and 25 batch features. The fixed projection matrices, optimizer and paper's weights are unavailable in the arXiv bundle. Use Gaussian projections divided by the square root of input dimension with CPU generator seed 20261204, archive both matrices, and standardize features on training rows only (population standard deviation floored at 1e-5). Train the 1735–64–15 ReLU predictor for 20 epochs, shuffled batches of 128 with AdamW, learning rate 0.001, default weight decay 0.01, seed 20261204. The objective is mean prefix BCE plus 0.02 times raw sigmoid-sum count MSE. No tuning on holdout.
- Evaluate count MAE and R² for both raw and cumulative-minimum sigmoid sums on held-out prompts. Compare accepted draft tokens divided by total full-width accepted drafts, actual slots per request, and committed tokens including one anchor per request. Compare rounded seeds before adjustment, uniform width eight, Algorithm 1's adjusted widths, score-optimal global prefix ranking the greedy D-cut ranking by cumulative top-1 draft probability at fixed width-eight budget, and the clairvoyant exact fixed-budget bound. Only the seed uses a different budget. At width eight, every cohort gets exactly eight slots per live request including anchors. Report both workloads and pooled counts. These single-step measurements condition on full-width trajectories and do not estimate runtime or serving throughput.

Before the main GPU run, we also specified a descriptive check of the paper’s motivation experiments. Run `python experiments/dscale/motivation.py MODEL_OUTPUT NEW_JSON` on the protected capture and already-frozen holdout split. It reports the mean full-width progress, an accepted-prefix histogram, tie-aware Spearman correlation between the mean top-1/top-2 draft gap and accepted length, and mean committed tokens for each even uniform window from 4 through 16. Every width is evaluated at the same full-width anchors.

## Reproduction

Stage the immutable z-lab files `config.json`, `model.safetensors`, and `modeling_dflash.py` from each pinned release into the corresponding directory under `$root/models`. The paths and expected hashes are in [weights.sha256](weights.sha256). Download the wheels pinned in [wheels.sha256](wheels.sha256) to `$root/wheels` on Clariden AArch64. Export a Git archive of the source commit including the target contracts, `methods/eagle`, `src`, `pyproject.toml`, this directory, and the archived input checksums named in [run.sh](run.sh). Write its commit to `SOURCE_REVISION` in the extracted directory. Copy `experiments/workload-shape/env-qwen3.toml` to `environment.toml` and set its workdir to the extraction directory.

On the Clariden login node run `bash experiments/dscale/submit.sh "$root"` to submit one node with four GH200s and the resolved EDF. The compute allocation executes `bash experiments/dscale/run.sh "$root"`. The launcher checks the image, source corpus, original greedy captures and target and draft weights. It records the node, job, environment, package versions, per-workload trace features and labels, projection matrices, split, model weights, and aggregate JSON under `$root/runs/$SLURM_JOB_ID`. No files containing prompts, tokens, or per-prompt features are published. For algorithm tests on a CPU with PyTorch and NumPy, run `python -m unittest discover -s experiments/dscale`.

To assess the five-percent decision threshold on these small samples, run `python experiments/dscale/sensitivity.py MODEL_OUTPUT NEW_JSON` on Clariden. For each model and workload, remove one eligible held-out prompt at a time, refill and drain the remaining streams using the original admission rule, and apply the already-fitted predictor. Calculate the observable oracle over DVL gain as (steps + oracle-accepted drafts) / (steps + DVL-accepted drafts) minus one. Report the range across removals as a sensitivity check. The script also records the full-set replay's count differences versus the primary runtime. The sensitivity was specified before the full GPU comparison produced results.

On Beverin, `beverin.sbatch` uses the shared frozen inputs and the checksum-pinned
native ROCm image. Pass the shared input root and the verified source extraction.
Allocate one exclusive MI200 node with four GPU devices, one task, and 32 CPUs.
The runner checks native BF16 matmul and attention on all four gfx90a devices,
then checks finite full-width DFlash features on the first archived HumanEval
prompt for each model. The full replay uses independent devices for all four
cells and runs the frozen descriptive and sensitivity analyses after fitting.
It records the selected device properties, resolved environment, source and
input checksums, package versions, and completed per-model and per-workload
artifacts under the Beverin job ID. The software and hardware backend can
change floating-point agreement with the archived trajectories, so retain the
reference-stable sensitivity check when interpreting the comparison.

## Accepted-length follow-up

`budget_sweep.py` uses the original request admission order, with one mandatory
anchor per live request. It returns accepted drafts per request-step at every
integer width from one through sixteen. Ranked policies use stable batch-order
ties and only accept prefixes. The archived Algorithm 1 arm adjusts its rounded
seed as before. D-cut ranks cumulative top-1 log probabilities. The exact
hindsight bound verifies acceptable draft positions first. The CPU tests compare
the bound with exhaustive feasible allocations for three-request cohorts at all
sixteen widths. Rebuilt cohorts re-evaluate predictors using the new live count.

The serving harness uses the pinned original DFlash weights in eager vLLM V2 at
TP=1. `engine-probe.sbatch` resolves the container and verifies the target and
draft checksums before launching. Its `probe` mode compares plain greedy outputs
with DFlash at C8 on short, deterministic prompts. It checks actual Qwen3
forward lengths at widths 1, 8, and 16 and requires an 8-by-15 proposal on each
checked step. The width-eight configuration alternates widths seven and nine
within the same target forward to exercise ragged packing. The job records raw
engine steps, command lines, source and image checksums, and a compatibility
summary.

The `profile` mode takes the frozen development prompt directory, final fit
directory, and a JSON map of target to selected predictor. It repeats the
plain and DFlash probes on the same physical GPU before measurement. It retains the first
eight prompts in each workload's frozen order and profiles every combination of
active count and width using the corresponding prefix of that set. The requests
in each cell enter in prompt-digest order, matching replay tie handling. The two
shuffled passes each measure up to the first 64 generated tokens. The final
profile honors natural stopping. The archived-controller diagnostic uses a
forced horizon to keep the cohort active. Each cell requires matching scheduled and
executed target counts. The complete engine-step time spans scheduling, model
execution, sampling and the controller update. The raw phase events also record
proposal, features, prediction, allocation, input and attention packing, target
forward, and target logits. The feature phase is inside the proposal phase.
`check_profile_replay.py` compares observed progress with full-width replay on
the same development prompts and identifies where their early token sequences
and finish reasons agree. It verifies the certified development reference and
trace hashes and the frozen fold and checkpoint hashes before using them. These
profiles cover an eager build and an early generated segment.

`serving_gate.py select` consumes only replay cohorts from the sealed
development freeze and the development cost profile. The audit binds the
development prompt IDs and digests, fitted checkpoint, projection archive,
target and head weight manifests, engine image, and physical GPU to the
profile. It freezes the best projected candidate width and
uniform fixed width. Runtime-tuned D-cut chooses among widths 4, 8, 12, and 16
for every cohort using estimated progress divided by profiled step time.
`serving_gate.py confirm` checks the frozen profile and development replay
diagnostic hashes before opening confirmation cohorts. It multiplies each
cell's progress by the measured development live-to-replay ratio, capped at
one for the candidate and floored at one for the baselines. It takes the lower
gain across all and reference-stable cohorts against the stronger baseline.
A setting requires a matched development ratio for each used cell. Progress
includes the anchor and elapsed time includes controller overhead. A corrected
gain strictly above five percent plus the greedy and actual-shape
checks is required to launch `trial` mode. The greedy check compares output
through the first stop token, including equal termination. The forced-horizon
probe retains full-sequence agreement as a separate diagnostic.
Phase timings add events to the wall-clock interval. A positive projection
from that instrumented profile requires a matched `wall-only` repeat before
launching a trial.

The live trial runs all six arm orders on separate engine starts in one GPU
allocation. It refills eight request slots as completions arrive and drives
inference through the engine API, with identical prompts and workload order
within each pair. It records useful output throughput using the prefix matching
the same-engine plain greedy result, end-to-end p95 request latency, p95 time to
first token and token agreement. Keep per-request outputs and raw references on
the cluster.
