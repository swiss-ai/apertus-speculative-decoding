# Sampled decisions at common prefixes on the original Chonk development group

At the first generated position, every matched snapshot/compact comparison agreed for 256 of 256 paired requests. Mean empirical total variation (TV) across the 16 prompts was 0.000. The plain V2 repeat control and the same-node V2 plain/snapshot comparisons also gave 256/256 and 0.000. All 1,792 recorded responses in the seven cells shared one observed first token. This initial position had no observed variation within a cell. Position two also gave zero empirical TV and 256/256 agreement in each comparison. The first observed variation came at positions four through six.

| Masked arms and pairing | Cell pairs | Mean empirical TV in each pair | Same first token at same seed in each pair |
|---|---:|---:|---:|
| Snapshot vs compact, corresponding repeats | 2 | 0.000 | 256/256 |
| Snapshot vs compact, opposite repeats | 2 | 0.000 | 256/256 |
| Snapshot vs itself and compact vs itself | 2 | 0.000 | 256/256 |
| Separate V2 runner control, plain vs itself | 1 | 0.000 | 256/256 |
| Separate V2 runner control, each plain repeat vs its same-node snapshot | 2 | 0.000 | 256/256 |

All cells used the same 16 rendered prompts, 16 request seeds per prompt, mask, tokenizer and T=1 sampling settings from development round 6. Job 4065749 supplied the two repeats per speculative backend. Job 4065679 supplied the two plain V2 masked repeats and its one masked snapshot cell in a separate allocation. The nine comparisons reuse 1,792 recorded responses across seven cells. For each prompt and pair, TV is half the sum of absolute differences in token counts divided by 16. The mean weights prompts equally. Paired agreement counts matching first tokens for the same prompt and request seed. Finite samples can miss rare tokens, and a seed can lead to different trajectories as batching changes. [Numeric counts and verified input digests](comparison.json)

## First position with observed variation

For each prompt, we found the longest initial token sequence shared by all 112 trajectories (16 draws in each of seven masked cells) and examined the next decision. The search capped at 64 generated positions and covered all 16 prompts. Counting the first generated token as position one, four prompts first varied at position four, ten at position five and two at position six. No trajectory ended before its prompt's first varying decision. The contexts leading up to each comparison were identical within that prompt.

| Pair of masked cells | Mean empirical prompt TV | Same token at same seed |
|---|---:|---:|
| Snapshot 1 vs compact 1 | 0.0078125 | 254/256 |
| Snapshot 2 vs compact 2 | 0.00390625 | 255/256 |
| Snapshot 1 vs compact 2 | 0 | 256/256 |
| Snapshot 2 vs compact 1 | 0.00390625 | 255/256 |
| Snapshot 1 vs snapshot 2 | 0.00390625 | 255/256 |
| Compact 1 vs compact 2 | 0.0078125 | 254/256 |
| Separate V2 control, plain 1 vs plain 2 | 0.0078125 | 254/256 |
| Separate V2 control, plain 1 vs snapshot | 0.03515625 | 235/256 |
| Separate V2 control, plain 2 vs snapshot | 0.03515625 | 235/256 |

The observed snapshot/compact differences at these early decisions were as small as their repeat-to-repeat differences. The separate V2 plain/snapshot comparison had larger empirical differences. The position for each prompt was selected using these same trajectories. The table is descriptive, with sixteen draws per prompt per cell and reused request seeds. It covers a single early branching decision on the selected development group. Later reasoning decisions, rare alternatives and sampled quality require additional evidence. [Second-position and data-dependent comparisons, integer numerators, coverage and digests](common-prefix/comparison.json)

## Reproduction

CPU transfer job 4066198 used one core for three seconds. The reducer verified the raw request files against the original serving summaries. The verified private project-store archive is `results-archive/chonk-v02-first-sampled-20261129/job-4066198`, manifest SHA-256 `bcc834a8d717f5b944c89f3cecb816fd98d6dff8af4ea8abef286c4d2bbd3ccc`. Its digest covers the aggregate, reducer, launcher, input receipts and tool provenance. [Archive manifest](remote-manifest.sha256) · [Slurm accounting](accounting.psv) · [Source revision and interpreter](provenance.txt)

To reproduce from the original private run directories with Python 3.11, execute from a checkout of `eddba9d22e8231551ea217396f295c8301867f45`.

```bash
python3 experiments/chonk-rollout/sampled-prefix/first_token.py "$RUN_ROOT" results/chonk/v02-live-20261129 "$NEW_OUTPUT"
```


The common-prefix extension ran on one CPU for five seconds in job 4066203. It reproduced the entire original first-position aggregate and checked the first token across both deployments. Its private project-store directory is `results-archive/chonk-v02-first-sampled-20261129/job-4066203`, manifest SHA-256 `4dd235465c888b6a15ecd5bdee03e0a48b01c03653affacf344b0e5b8eae98e1`. From source `d5ece09653952c6344d62c887f1f28424b890a89`, add `--common-prefix` to the same command and select a fresh output file. [Archive manifest](common-prefix/remote-manifest.sha256) · [Slurm accounting](common-prefix/accounting.psv) · [Source revision and interpreter](common-prefix/provenance.txt)
