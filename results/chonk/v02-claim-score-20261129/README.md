# Chonk v0.2 structured DAPO claim reward

On three additional development groups, compact replay completed rollouts 2.23%, 5.18% and 3.52% sooner than snapshots at the same cache budget. The pinned SFT claim reward credited **496/768 snapshots (64.58%) and 499/768 compact draws (64.97%)**, a difference of **+0.39 percentage points** (two-sided 95% interval **−2.86 to +3.91**). The original last-box diagnostic credited **469/768 vs 456/768**, or **−1.69 points** (−5.08 to +1.56). Both intervals include zero. These 48 prompts leave the direction of a sampled quality difference and distributional equivalence unresolved. [Paired differences](rounds024-contrast.json) · [Prompt-level counts](rounds024-counts.json)

![Group completion times and paired uncertainty for two answer definitions](rollout-time-and-quality.png)

| Development group | Snapshot seconds | Compact seconds | Group time saved | Snapshot / compact generated tokens |
|---|---:|---:|---:|---:|
| Round 0 | 249.86 | 244.28 | 2.23% | 1,588,123 / 1,621,521 |
| Round 2 | 233.50 | 221.40 | 5.18% | 1,572,159 / 1,593,984 |
| Round 4 | 268.76 | 259.28 | 3.52% | 1,775,514 / 1,797,195 |

Snapshot and compact each served 768 requests across these groups. All 1,536 recorded requests returned successfully, carried server timing and emitted zero forbidden tokens. Summing the three group times gives 752.11 s for snapshots and 724.97 s for compact, a 3.61% reduction. The original round-six reductions of 22.60% and 28.08% came from the historically slow group. Extra groups shared the same target, drafter, per-prompt seeds, 16 GiB cache limit and physical node within allocation 4065983. Four deployments ran in the order snapshot, compact, snapshot, compact, reversing the arm measured first for the middle group. [Timing inputs and source hashes](timing-figure-inputs.json)


The Apertus 2 SFT math recipe grades the last structured `claim` in a successfully parsed generation. Rescoring the same 16-prompt rollout group through that contract gives **261/512 snapshot matches and 252/512 compact matches**, a paired compact-minus-snapshot difference of **−1.76 percentage points** (two-sided 95% prompt-cluster bootstrap −5.66 to +2.15). The prespecified last-box-in-the-entire-generation diagnostic reproduced its earlier values, **291/512 vs 268/512**, or −4.49 points (−9.57 to +0.39). The two metrics answer different questions. A single development group cannot establish equivalence. [Counts](round6-counts.json) · [Paired differences](round6-contrast.json)

## What was graded

We reconstructed the source pinned by Yu's prompt renderer and followed the SFT recipe through 17 configuration files. Together they select the `apertus2` output format, `claim` reward frame, HF Math-Verify and a zero multiplier on token-limit truncation. NeMo's `parse_output` calls the reference Apertus token-ID parser. A malformed burst receives an empty claim even if it contains an earlier complete-looking answer. In a well-formed burst, the parser takes the final claim and uses its payload unchanged. The math worker wraps the manifest reference in a LaTeX box, extracts the prediction using its standard expression/LaTeX configuration and returns binary credit. We preserve raw and truncation-shaped scores separately. [Pinned SFT format](https://github.com/swiss-ai/rl-infra/blob/ba9c0f0c59ec4d63c1b40259151c2fc6112630ba/experiments/grpo-chonk/apertus2-format.yaml) · [Pinned truncation configuration](https://github.com/swiss-ai/rl-infra/blob/ba9c0f0c59ec4d63c1b40259151c2fc6112630ba/experiments/grpo-chonk/grpo-skip-zero-adv-truncated-zero.yaml) · [Source hashes and recipe inheritance](recipe.json)

The evaluator uses `apertus-common` commit `494c2be79080aa8fbcd46409b96560f72707cd69`, the NeMo fork at `f196ef0a1ccb54d6ce71cd63277fb6a0e01168db` and the format patches in `rl-infra` commit `ba9c0f0c59ec4d63c1b40259151c2fc6112630ba`. The pinned NeMo merge requests leave the scoring files unchanged. We apply the recipe's patches to the parser and math environment, then load its exact `HFVerifyWorker.verify` implementation synchronously without the Ray actor wrapper. Math-Verify is 0.9.0 and latex2sympy2-extended is 1.11.0. A synthetic two-claim plus reply case checks that the last claim wins, and a truncated negative case verifies that a malformed burst receives no claim. Correct, wrong and empty answers exercise the grader. The per-response result is an offline replay of the pinned SFT recipe on the recorded tokens. The v0.2 live trainer's configuration overrides, group filtering, policy update and reward logs are outside this trace. [Parser library](https://github.com/swiss-ai/apertus-common/tree/494c2be79080aa8fbcd46409b96560f72707cd69) · [Source export](../../../experiments/chonk-rollout/claim-check/export_worker.py) · [Scorer](../../../experiments/chonk-rollout/claim-check/score_claim.py)

## Stop tokens and metric differences

The vLLM completion stream returns the generated token-ID deltas, which the capture client concatenates without detokenizing, stripping or adding an end token. The declared stop ID is 12, `<|wait|>`. For round six, all 841 naturally stopped responses retained terminal ID 12 and none of the 183 length-limited responses ended in it. No row contained an earlier wait ID. The scorer passed the exact recorded list to the parser, marked only `finish_reason=length` as truncated and used the recipe's zero multiplier on those rows. None of the length-limited rows received unshaped claim credit. A nonempty claim was present in 310 snapshot and 304 compact outputs. Snapshot had 47 correct claims without a correct box and 77 correct boxes without a correct claim. Compact had 44 and 60 respectively.

On rounds 0/2/4, all 1,337 naturally stopped rows retained terminal ID 12, including 672 for snapshot and 665 for compact. None of the 199 length-limited rows ended in wait or earned unshaped claim credit. No row contained an earlier wait. There were 542 nonempty snapshot claims and 540 compact claims. For snapshots, 89 correct claims lacked a correct box and 62 correct boxes lacked a correct claim. For compact, these counts were 109 and 66.

Each arm's two round-six repeats use the same prompt identities and seeds. We pool their 32 draws per prompt, then bootstrap the 16 paired prompt differences with replacement, 10,000 draws and fixed seed 20261129. The three independent development groups use a distinct 48-prompt cohort, with 16 samples per prompt per backend. The report preserves the prespecified box measure alongside the subsequently identified structured reward. [Contrast definition](../../../experiments/chonk-rollout/claim-check/contrast.py)

## Private reproduction

CPU transfer job 4066061 scored the initial 1,024 requests from deployment 4065749 with six reserved CPU cores in 21 seconds. The exact Python 3.13.15 runtime, dependencies, parser, grader, configs and nonsecret source receipts are retained under `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/chonk-v02-claim-score-20261129`. The immutable runtime archive SHA-256 is `6eed27ff7086906626c81aa7cf374c1ff1198808f5ddb9d05b358067033ea4a7`. The input target tokenizer SHA-256 is `18c0daf11c4f1c8055f497f2c271060e3dacc64c18fe5d7ac912f90ec8b6430b`. Generated token IDs, parsed claims and reference answers stay on Clariden. [Job manifest](4066061.sha256) · [Slurm accounting](4066061-slurm.psv) · [Launcher](../../../experiments/chonk-rollout/claim-check/score_claim.sbatch)

CPU transfer job 4066062 scored the 1,536 replication records in 21 s on six reserved cores. The initial and replication offline scorers together used zero GPUs. [Replication receipt](4066062.sha256) · [Slurm accounting](4066062-slurm.psv)

To repeat the reduction on an x86_64 transfer node, unpack the checked runtime into a new private directory. `$SCORE` points to an archived scoring job and `$RUN` to its retained serving deployment. The launcher records the exact input digests for each job. Each output filename must be new.

```bash
tar xzf "$ARCHIVE/runtime-494c2be7/runtime.tgz" -C "$PRIVATE_WORK"
export PYTHONPATH="$PRIVATE_WORK/runtime-deps:$SCORE" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_TORCH=0
"$PRIVATE_WORK/cpython-3.13.15-linux-x86_64-gnu/bin/python3.13" "$SCORE/score_claim.py" "$RUN" "$TARGET" "$NEW/counts.json" --cpus 6
python3 experiments/chonk-rollout/claim-check/contrast.py "$NEW/counts.json" "$NEW/contrast.json"
```
