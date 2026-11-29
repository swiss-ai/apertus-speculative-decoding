# First sampled token on the original Chonk development group

At the first generated position, every matched snapshot/compact comparison agreed for 256 of 256 paired requests. Mean empirical total variation (TV) across the 16 prompts was 0.000. The plain V2 repeat control and the same-node V2 plain/snapshot comparisons also gave 256/256 and 0.000. All seven cells contained just one observed first token apiece. This initial position had no observed variation within a cell. Later sampling decisions and the full rollout distribution remain open.

| Masked arms and pairing | Cell pairs | Mean empirical TV in each pair | Same first token at same seed in each pair |
|---|---:|---:|---:|
| Snapshot vs compact, corresponding repeats | 2 | 0.000 | 256/256 |
| Snapshot vs compact, opposite repeats | 2 | 0.000 | 256/256 |
| Snapshot vs itself and compact vs itself | 2 | 0.000 | 256/256 |
| Separate V2 runner control, plain vs itself | 1 | 0.000 | 256/256 |
| Separate V2 runner control, each plain repeat vs its same-node snapshot | 2 | 0.000 | 256/256 |

All cells used the same 16 rendered prompts, 16 request seeds per prompt, mask, tokenizer and T=1 sampling settings from development round 6. Job 4065749 supplied the two repeats per speculative backend. Job 4065679 supplied the two plain V2 masked repeats and its one masked snapshot cell in a separate allocation. The nine comparisons reuse 1,792 recorded responses across seven cells. For each prompt and pair, TV is half the sum of absolute differences in token counts divided by 16. The mean weights prompts equally. Paired agreement counts matching first tokens for the same prompt and request seed. Finite samples can miss rare tokens, and a seed can lead to different trajectories as batching changes. [Numeric counts and verified input digests](comparison.json)

CPU transfer job 4066198 used one core for three seconds. The reducer verified the raw request files against the original serving summaries. The verified private project-store archive is `results-archive/chonk-v02-first-sampled-20261129/job-4066198`, manifest SHA-256 `bcc834a8d717f5b944c89f3cecb816fd98d6dff8af4ea8abef286c4d2bbd3ccc`. Its digest covers the aggregate, reducer, launcher, input receipts and tool provenance. [Archive manifest](remote-manifest.sha256) · [Slurm accounting](accounting.psv) · [Source revision and interpreter](provenance.txt)

To reproduce from the original private run directories with Python 3.11, execute from a checkout of `eddba9d22e8231551ea217396f295c8301867f45`.

```bash
python3 experiments/chonk-rollout/sampled-prefix/first_token.py "$RUN_ROOT" results/chonk/v02-live-20261129 "$NEW_OUTPUT"
```
