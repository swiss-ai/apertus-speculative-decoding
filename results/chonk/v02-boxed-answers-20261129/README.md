# Sampled DAPO boxed answers on Chonk v0.2 development groups

## Independent confirmation on development rounds 0, 2 and 4

Across 48 new prompts, the last boxed integer was correct on **469/768** snapshot draws (61.07%) and **456/768** compact draws (59.38%). The compact-minus-snapshot difference was **−1.69 percentage points** (95% paired prompt-bootstrap interval **−5.08 to +1.56**). Crediting only correct and naturally stopped outputs gave 467/768 versus 454/768 and the same interval. The context cap was reached in 96/768 snapshot outputs and 103/768 compact outputs. The study specified the boxed endpoint before observing these 48 prompts, without an equivalence margin. The dedicated claim-frame reward uses a separate parser. [Frozen protocol](../../../experiments/chonk-rollout/answer-check/README.md#independent-development-round-confirmation) · [Counts and paired intervals](independent-contrast.json)

| Development group | Snapshot wall (s) | Compact wall (s) | Wall reduction | Output throughput gain | Box correct out of 256, snapshot / compact |
|---|---:|---:|---:|---:|---:|
| 0 | 249.86 | 244.28 | 2.23% | 4.43% | 139 / 131 |
| 2 | 233.50 | 221.40 | 5.18% | 6.93% | 159 / 161 |
| 4 | 268.76 | 259.28 | 3.52% | 4.92% | 171 / 164 |

Each backend used the same node, inputs, seeds and 16 GiB per GPU at k=3. All 1,536 requests succeeded, including engine timing, with zero forbidden emissions. Compact produced more tokens in each new group. Its summed group time fell 3.61%. The serving job 4065983 used 3.12 GH200-hours on nid006296. CPU job 4065987 checked and scored six cells in 11 s on nid001154 using source `51f60f58522c1520a963f9e7fcd9891b86ab077b`. Its checksummed private archive is `results-archive/chonk-v02-answer-check-20261129/job-4065987` on Clariden, with manifest SHA-256 `4d5d87006d235b962addbba2ef1fbb31e7670b4ee154a0ca393d5a7bab3320a7`. [Timing inputs and hashes](replication-timings.json) · [Score archive manifest](4065987-manifest.sha256)

## Original diagnostic on development round 6

At the same 16 GiB cache budget and on the same node, the last boxed integer matched the reference in 291 of 512 sampled snapshot continuations (56.8%) and 268 of 512 compact continuations (52.3%). The estimated compact-minus-snapshot difference was −4.49 percentage points, with a 95% paired prompt-bootstrap interval of −9.57 to +0.39 points. Restricting credit to correct answers that also stopped naturally gave −4.10 points (−8.98 to +0.39). Quality equivalence remains open.

| Matched deployment | Repeat 1 correct / 256 | Repeat 2 correct / 256 | Context-limit finishes, repeats 1 / 2 |
|---|---:|---:|---:|
| Snapshots | 150 | 141 | 39 / 50 |
| Compact | 126 | 142 | 44 / 50 |

Results come from 16 distinct prompts, each with 16 seeds per cell. The compact-minus-snapshot change in context-limited outputs was +0.98 points (−3.12 to +5.08). Using the separate same-node V2 plain control, DSpark snapshots scored +1.76 points relative to the mean of the two plain masked repeats (−3.91 to +7.03). The statistic scores the last literal boxed integer in the complete decoded output. Equivalent expressions and formatting may receive no credit, and a box can appear in intermediate reasoning. These checks do not measure the production reward or token-distribution equivalence. [Scoring protocol](../../../experiments/chonk-rollout/answer-check/README.md) · [All cells, contrasts and request hashes](comparison.json)

Transfer job 4065777 decoded 16 cells with the original Chonk tokenizer and checked the hashes of the inputs. All scoring ran on CPU and took 27 seconds. The complete per-prompt counts and checksums remain at `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/chonk-v02-answer-check-20261129/job-4065777`. Transfer jobs 4065689 and 4065730 exited before scoring because of the interpreter on the x86 transfer node. Job 4065735 verified the corrected scorer on four available cells. [Archive manifest](remote-manifest.sha256)
