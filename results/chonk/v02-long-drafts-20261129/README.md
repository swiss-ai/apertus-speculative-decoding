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

| Block | Preempted Slurm job | Allocated seconds | Arms that completed | Dec 4 retry |
|---|---:|---:|---|---:|
| Round 6, first repeat | 4067337 | 2,927 | Compact 3, snapshots 5, compact 5, snapshots 7 | 4106104 |
| Round 6, second repeat | 4067333 | 2,135 | Compact 7, snapshots 7 | 4106112 |
| Round 0 | 4067334 | 2,064 | Snapshots 5, compact 5, snapshots 7 | 4106119 |
| Round 2 | 4067336 | 2,925 | Compact 5, snapshots 7, compact 7, compact 3 | 4106122 |
| Round 4 | 4067335 | 2,064 | Snapshots 7, compact 7 | 4106124 |

The smoke allocation `4067332` used 2,258 seconds on `nid007095`. The serial control `4067370` used 2,034 seconds on `nid006696`. Together the seven original four-GPU allocations used 18.23 GH200 GPU-hours. The smoke and both sets of full blocks use serving source `ec1d7dea61da1f9cca8d70611fa11916fa3941ca`. The first retry started on debug with a 90-minute budget. Clariden's job limit refused a second debug submission. The other four retries were submitted to normal.

The serial control reproduced all 16 greedy continuations and their selected token log probabilities on repeat for plain and each speculative setting. Compact and snapshots agreed on 9/16 entire continuations at five drafts and 10/16 at seven. Every first split shared the same top-two token choices. This checks natural greedy continuations. Separate untimed job `4106225` will compare full-model next-token scores on 47 forced-prefix cases, including ten short terminal windows. The diagnostic source is `1c0dff469507f5a43f894eb51657640c3aea1b85`.

Archive jobs `4067369` and `4067372` completed with checksums for every original GPU allocation. The original grading and reduction jobs `4067373` and `4067377` were canceled before starting.

| Dec 4 processing | Slurm job | Role |
|---|---:|---|
| Matched runs archive | 4106158 | Archive all five retries after they finish |
| Answer grading | 4106159 | Score the 6,400 responses after all five retries pass |
| Smoke summary | 4106212 | Completed, with receipts in `smoke-report-20261204-v2` |
| Timing and quality report | 4106211 | Reduce the timed groups once grading finishes |
| Forced-prefix archive | 4106232 | Archive the full-target diagnostic after any terminal outcome |
| Final report | 4106247 | Verify the archived diagnostic and score gates |

The first CPU smoke reduction `4106181` failed because the inherited Python executable targeted ARM. The replacement uses the scorer's pinned x86 Python. The pending original report job `4106180` was canceled before starting. Raw prompts, answers, and token-logit traces stay in the protected Clariden campaign directory `chonk-v02-long-drafts-20261129`.

## First completed matched block

Compact replay at three draft tokens finished the first slow group in **280.90 s**. Five tokens took 6.05% longer and seven took 11.23% longer. The frozen rule requires both slow-group repeats to beat three tokens, so neither longer draft can qualify as the default in this experiment. The remaining four blocks and answer grading will establish how timing and quality vary across the full workload. [Decision rules](../../../experiments/chonk-rollout/long-draft-protocol.md)

| State | Draft tokens | Time for all 256 answers | Generated tokens | Answers at length limit |
|---|---:|---:|---:|---:|
| Compact | 3 | 280.90 s | 2,356,682 | 42 |
| Snapshots | 5 | 409.92 s | 2,390,912 | 47 |
| Compact | 5 | 297.90 s | 2,431,418 | 48 |
| Snapshots | 7 | 441.26 s | 2,387,932 | 45 |
| Compact | 7 | 312.44 s | 2,402,746 | 48 |

At the same draft length, compact replay reduced time versus snapshots by 27.33% at five and 29.19% at seven in this block. Each arm ran the same 16 prompts with 16 samples each. Measured time spans client barrier release through the last answer. CPU job `4108118` checked all 1,280 raw request records, reconciled completion times and token counts, and verified the common input and deployment settings. GPU job `4106104` occupied four GH200s for 56 min 52 s (3.79 GPU-hours). [Aggregate, run identity and checksums](round-6-r0.json) · [Rerun procedure](../../../experiments/chonk-rollout/long/README.md)

The last finisher started streaming at 216.11 s with five-token snapshots and 231.94 s with seven-token snapshots, measured from each request's dispatch. The corresponding compact replay finishers started streaming at 1.75 s and 1.29 s. The identity of the last finisher can vary across deployments. Time to first token includes queueing and prefill.

Compact replay accepted an average of 1.56, 1.93 and 2.11 draft tokens per proposal at depths three, five and seven, respectively. At 16 requests per GPU, both longer depths took more time than depth three in each 256-token fixed-work repeat, with the intended load and zero preemptions. In the natural slow group, they also generated 3.17% and 1.95% more output tokens, respectively. These output length differences contribute to the measured group times. The fixed-work runs isolate the cost at a common load and output length.
