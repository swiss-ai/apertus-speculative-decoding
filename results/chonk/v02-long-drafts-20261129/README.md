# Chonk v0.2 compact replay at three, five and seven draft tokens

**Keep compact replay at three draft tokens as the speed reference.** It finished first in all five matched blocks. Five- and seven-token compact replay saved 18.72% and 22.29% of total elapsed time versus same-length snapshots, respectively. Both longer depths missed the speed and answer-reward requirements for replacing three tokens. The full-model forced-prefix score check exceeded tolerance in every speculative arm, including the three-token reference. [Frozen experiment protocol](../../../experiments/chonk-rollout/long-draft-protocol.md)

![Completion times for all five matched blocks, initial per-GPU admission, and paired answer-reward intervals](timing-admission-quality.png)

## Whole-group completion time

Each block ran all five arms consecutively on the same four-GH200 node. The second round 6 block reversed the deployment order. Each cell released the same 256 requests from one client barrier, with 16 samples per prompt and identical seeds across arms. The timer ended at the last completed response. The serving setup used the same Chonk v0.2 target and DSpark drafter, 16 GiB cache per GPU, FP8 attention KV, TP1 × DP4 × EP4, temperature 1, the 120-token mask and a 16,384-token context. All 6,400 responses in the 25 timed cells passed the request, mask and verification-depth checks. These are development groups. [Serving recipe](../../../experiments/chonk-rollout/long/README.md) · [Cell metrics and provenance](matrix.json)

| Development block | Compact 3 | Snapshots 5 | Compact 5 | Snapshots 7 | Compact 7 |
|---|---:|---:|---:|---:|---:|
| Round 6, first | 280.90 s | 409.92 s | 297.90 s | 441.26 s | 312.44 s |
| Round 6, repeat | 281.23 s | 401.44 s | 293.29 s | 447.53 s | 318.60 s |
| Round 0 | 247.42 s | 269.53 s | 258.62 s | 303.30 s | 268.38 s |
| Round 2 | 217.43 s | 255.30 s | 228.53 s | 287.77 s | 238.17 s |
| Round 4 | 259.29 s | 330.29 s | 276.27 s | 365.97 s | 296.80 s |

- **Five vs three compact draft tokens.** The slow round took 6.05% and 4.29% longer. The three other rounds all lost, with 5.43% longer summed time.
- **Seven vs three compact draft tokens.** The slow round took 11.23% and 13.29% longer. The three other rounds all lost, with 10.94% longer summed time.
- **Compact replay vs same-length snapshots.** Compact replay won every block. It saved 26.94–27.33% at five tokens and 28.81–29.19% at seven in the two slow repeats. Summed time over the other three rounds fell 10.72% and 16.06%, respectively.

Promotion required winning both slow repeats, with mean percentage savings greater than the gap between repeats, and winning at least two of the other three rounds with lower total time. Both longer depths missed the first and replication requirements. [Timing contrasts by block](matrix.json)

## Admission and fixed output work

| Arm | Initially running / queued per GPU | Two repeats at 16 requests/GPU | Mean accepted draft tokens per proposal in natural groups |
|---|---:|---:|---:|
| Compact 3 | 64 / 0 | 3.675 s / 3.502 s | 1.561 |
| Snapshots 5 | 37 / 27 | 3.983 s / 3.617 s | 1.953 |
| Compact 5 | 64 / 0 | 3.691 s / 3.779 s | 1.945 |
| Snapshots 7 | 27 / 37 | 4.007 s / 3.824 s | 2.124 |
| Compact 7 | 64 / 0 | 3.938 s / 3.860 s | 2.119 |

Compact replay admitted 27 and 37 more requests per GPU at five and seven tokens under the controlled 64-per-GPU offer. On round 6 the last finisher queued for 199–242 s across the snapshot arms and had zero recorded scheduler queue time under compact replay. Across all blocks, the two snapshot arms recorded 464 and 392 request-preemption events. Each compact arm recorded zero. The identity of the last finisher varied across arms.

Both longer compact drafts accepted more draft tokens per proposal and took longer in each fixed-work repeat at 16 requests per GPU. All 20 fixed-work cells at 1 or 16 requests per GPU produced 256 tokens per request at the intended admitted load without preemptions. Across the natural groups, compact five generated 0.43% fewer tokens than compact three and compact seven generated 1.46% more. These results combine the cost of longer verification and state recovery with sampled acceptance. They leave the individual kernel costs unmeasured. [Admission, fixed-work and scheduler counters](matrix.json)

## Answer reward

The pinned training recipe uses Math-Verify and assigns zero credit at the output cap. Each arm generated 1,280 answers. Reward differences and 95% bootstrap intervals weight the 64 distinct prompts equally and keep both round 6 repeats in the same prompt cluster. The credit counts are raw totals across responses. [Grader recipe and postprocessing](../../../experiments/chonk-rollout/long-v028/postprocessing.md)

| Compact replay comparison | Credit counts, compact / reference | Paired reward difference | 95% interval |
|---|---:|---:|---:|
| Five vs three compact tokens | 749 / 755 | −0.88 pp | −3.17 to +1.37 pp |
| Seven vs three compact tokens | 720 / 755 | −2.78 pp | −5.32 to −0.24 pp |
| Five vs five-token snapshots | 749 / 745 | +0.05 pp | −2.93 to +3.08 pp |
| Seven vs seven-token snapshots | 720 / 741 | −1.71 pp | −4.93 to +1.42 pp |

Both longer depths missed the −3 pp minimum lower bound versus compact three. The same-length snapshot comparisons span zero. Output-cap rates were 15.00%, 15.94%, 14.92%, 14.84% and 15.78% for compact three, snapshots five, compact five, snapshots seven and compact seven, respectively. [Per-cell grade counts and paired intervals](matrix.json)

## Correctness

The trained-layer checks covered recurrent and convolution state across all 31 recurrent layers at widths six and eight. The untimed full-target diagnostic then measured next-token scores under exact serial matching histories across 47 forced-prefix cases, including ten short terminal windows. It compared scores at verification and after state commit with two plain serial replays per case and stage. All 94 plain-repeat comparisons met both tolerances. Of the 188 speculative-versus-plain comparisons, 74 exceeded at least one tolerance.

| Arm | Speculative-vs-plain comparisons outside tolerance | Max absolute logit difference | Max RMS logit difference |
|---|---:|---:|---:|
| Compact 3 | 12 / 28 | 0.938 | 0.143 |
| Snapshots 5 | 14 / 36 | 0.996 | 0.146 |
| Compact 5 | 10 / 36 | 0.719 | 0.130 |
| Snapshots 7 | 16 / 44 | 0.719 | 0.130 |
| Compact 7 | 22 / 44 | 0.719 | 0.129 |

The preregistered limits were 0.50 absolute and 0.10 RMS. Slurm job `4106225` exited with the failed check and the result was archived. The score differences occurred with both storage methods, including at the three-token speed reference. The diagnostic leaves their cause unresolved and the timing conclusion applies to the measured setup. [Diagnostic procedure](../../../experiments/chonk-rollout/long-v028/forced_prefix/README.md) · [Aggregate correctness receipt](matrix.json)

## Compute and artifacts

The campaign used **38.19 GH200 GPU-hours** across 13 allocations, including **17.69 GPU-hours** for the five matched blocks and **2.27 GPU-hours** for the forced-prefix check. Five original full-batch allocations were preempted after 15 of their 25 cells completed. Their complete and partial records were archived and the five matched blocks were rerun. The reported timing matrix uses the complete matched blocks. [Slurm accounting](accounting.psv)

| Matched block | Preempted job | Completed job | Completed job node |
|---|---:|---:|---|
| Round 6, first | 4067337 | 4106104 | nid007649 |
| Round 6, repeat | 4067333 | 4106112 | nid007237 |
| Round 0 | 4067334 | 4106119 | nid006077 |
| Round 2 | 4067336 | 4106122 | nid005425 |
| Round 4 | 4067335 | 4106124 | nid006265 |

The timed serving revision was `ec1d7dea61da1f9cca8d70611fa11916fa3941ca`. CPU jobs `4106159`, `4106158` and `4106232` graded the answers and archived the matched runs and diagnostic. Final reducer `4106247` checked the grade and diagnostic receipts and produced the final report under `chonk-v02-long-drafts-20261129/report-final-20261204` in the protected Clariden results archive. The archive holds raw requests, logs, images and overlay receipts, exact commands, model and corpus hashes, grading details and per-case token-logit traces. The shareable aggregate retains checksums, deployment order, timings and grade counts. [Archive manifest digests](archive-manifests.sha256) · [Independent first-block audit](round-6-r0.json) · [Postprocessing entry points](../../../experiments/chonk-rollout/long-v028/postprocessing.md)
