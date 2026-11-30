# Chonk v0.2 longer drafts · interim results

On four GH200s with a 16 GiB cache budget per GPU, compact replay started all 64 offered requests per GPU at both five and seven draft tokens. At the same budget, snapshots started 37 at five tokens and 27 at seven. The probe offered 256 requests with explicit rank routing and checked simultaneous running and waiting counts before the first completion. All five arms returned HTTP 200 for every offer and emitted zero forbidden tokens during the probe.

| Draft length | State storage | Running per GPU | Queued per GPU | Running across four GPUs | Fixed 16 requests per GPU, two repeats |
|---:|---|---:|---:|---:|---|
| 3 | Compact replay | 64 | 0 | 256 | 3.675 s / 3.502 s |
| 5 | Snapshots | 37 | 27 | 148 | 3.983 s / 3.617 s |
| 5 | Compact replay | 64 | 0 | 256 | 3.691 s / 3.779 s |
| 7 | Snapshots | 27 | 37 | 108 | 4.007 s / 3.824 s |
| 7 | Compact replay | 64 | 0 | 256 | 3.938 s / 3.860 s |

The fixed-work tests forced 256 output tokens per request. All 20 cells observed the intended load of 1 or 16 requests per GPU and reconciled the recorded draft-depth counters. At 16 requests per GPU, the faster method changed between repeats at both longer depths. Both trained-prefix checks covered all 31 recurrent layers at verification widths of six and eight, with zero through full draft acceptance. [Experiment protocol](../../../experiments/chonk-rollout/long-draft-protocol.md)

## Full-batch status

Clariden preempted all five full-batch jobs after 15 of 25 planned 256-answer cells completed. Three active cells had persisted partial request records. The complete cells passed the request, mask and counter checks. Each complete comparison will be rerun as a block on one node to preserve the planned matching.

| Block | Original Slurm job | Arms that completed |
|---|---:|---|
| Round 6, first repeat | 4067337 | Compact 3, snapshots 5, compact 5, snapshots 7 |
| Round 6, second repeat | 4067333 | Compact 7, snapshots 7 |
| Round 0 | 4067334 | Snapshots 5, compact 5, snapshots 7 |
| Round 2 | 4067336 | Compact 5, snapshots 7, compact 7, compact 3 |
| Round 4 | 4067335 | Snapshots 7, compact 7 |

The smoke allocation was `4067332` on `nid007095`. It used 2,258 allocated seconds, or 2.51 GH200 GPU-hours. The smoke and first five full blocks used serving source `ec1d7dea61da1f9cca8d70611fa11916fa3941ca`. The separate serial control was submitted as `4067370`. Archive, score and report jobs were submitted as `4067369`, `4067372`, `4067373` and `4067377`. Their outputs need verification after access is restored. Raw prompts, answers, and token-logit traces stay in the protected Clariden campaign directory `chonk-v02-long-drafts-20261129`.

The observed admission gain answers the capacity question. Whole-batch timing, sampled answer quality, and the choice of draft-length default remain pending. [Rerun procedure](../../../experiments/chonk-rollout/long/README.md)
