# Apertus 1.5 8B DSpark on the pinned vLLM engine

Clariden job **4083376** completed in 705 seconds on one four-GPU GH200 node
(`nid006288`, 0.783 allocated GPU-hours). This run used the two frozen epoch-10
checkpoint directories and the pinned target revision. See the collected
[identities](8b-20261201T174134Z/identities.json) and
[repository, command and allocation receipt](8b-20261201T174134Z.provenance.txt.gz).
The [resolved environment](8b-20261201T174134Z.environment.toml),
[image digest](8b-20261201T174134Z.image.sha256), and
[four patch digests](patches.sha256) identify the engine.

## Greedy output

The thinking-off cases were the same first six records from the SHA256-verified
held-out corpus used in job 3804151. The thinking-on cases were the first six
records from the 1,024-token thinking-on acceptance probe. Greedy captures capped
both modes at 384 output tokens. Each of the two deployments ran two captures
per arm with the same request seeds. GPU assignments reversed for the second
deployment, and the control captured the same prompts with the target alone.
This preserved the earlier prefix, edit and token-count margins. Calibration
using only the plain controls reached the same verdicts as calibration that
also used each speculative arm's own repeats.

| Arm and mode | Exactly matching case counts, A then B | Worst prefix fraction, A then B | Worst normalized edit, A then B | Max token-count difference, A then B | Gate |
| --- | --- | --- | --- | --- | --- |
| Thinking-off k=3 | 6/6, 6/6 | 1.000, 1.000 | 0.000, 0.000 | 0, 0 | Pass |
| Thinking-off k=7 | 4/6, 2/6 | 0.183, 0.036 | 0.5025, 0.5139 | 0, 27 | Fail |
| Thinking-on k=7 | 1/6, 1/6 | 0.018, 0.018 | 0.6224, 0.6224 | 0, 0 | Fail |

Every plain comparison matched 6/6 in both thinking modes. Each speculative
arm was internally repeatable within a deployment. Across deployments the
thinking-off k=7 arm matched 2/6, and the thinking-off k=3 and thinking-on
k=7 arms each matched 6/6. The thinking-off k=7 arm reproduced the earlier
worst-case result in deployment A, including the 137-character common prefix.
At k=3 the same thinking-off head was exact on these six prompts. The observed
failure therefore depends on the speculative operating point. These captures
do not determine whether numeric rounding, a different target kernel path,
or another shared verification effect accounts for the first divergent token.
[Calibrated reports](8b-20261201T174134Z/calibrated/) · [Summary](8b-20261201T174134Z/greedy-summary.json) · [Earlier result](https://github.com/swiss-ai/apertus-speculative-decoding/tree/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/results/8b/small-drafter/recovery-20261031)

## Accepted proposals

Each cell served the same 64 math and HumanEval prompts at C=8, temperature 0
and top-p 1. The thinking-off probe capped generations at 384 tokens, and the
thinking-on probe used a 1,024-token cap. One deployment per cell served the
probe. All eight cells completed 64/64 requests. Accepted length includes the
target token, calculated as 1 + accepted draft tokens / draft steps.

| Drafter | k | Thinking-off probe accepted length | Thinking-on probe accepted length |
| --- | ---: | ---: | ---: |
| Thinking-off | 3 | 3.764 | 3.106 |
| Thinking-off | 7 | 6.675 | 4.298 |
| Thinking-on | 7 | 6.410 | 5.713 |

The thinking-mode pairs produced accepted proposals. The two k=7 head
comparisons also reproduced the expected advantage for training in the
matching mode. Greedy comparisons above used a separate six-case capture
per mode and apply only to their stated settings. [Probe cells](8b-20261201T174134Z/a/)

The archive includes immutable cells, source hashes and derived calibration
reports. The request records contain timings, prompt IDs, token counts and
output hashes. The workload records and decoded captures remain in the
restricted cluster run directory. Verify the mirror with
`sha256sum -c SHA256SUMS` from this directory. Metrics snapshots and the
allocation receipt are lossless gzip files. The original-byte hashes remain in
`8b-shareable-4083376.sha256`. The source archive
SHA256 was `0275880847957db3f90fbd1110c9ac18eaa19a5c66a76bbe5f0f974b26a18499`.
