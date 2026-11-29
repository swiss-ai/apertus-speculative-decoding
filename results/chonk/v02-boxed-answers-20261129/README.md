# Sampled DAPO answers on development round 6

At the same 16 GiB cache budget and on the same node, the last boxed integer matched the reference in 291 of 512 sampled snapshot continuations (56.8%) and 268 of 512 compact continuations (52.3%). The estimated compact-minus-snapshot difference was −4.49 percentage points, with a 95% paired prompt-bootstrap interval of −9.57 to +0.39 points. Restricting credit to correct answers that also stopped naturally gave −4.10 points (−8.98 to +0.39). Quality equivalence remains open.

| Matched deployment | Repeat 1 correct / 256 | Repeat 2 correct / 256 | Context-limit finishes, repeats 1 / 2 |
|---|---:|---:|---:|
| Snapshots | 150 | 141 | 39 / 50 |
| Compact | 126 | 142 | 44 / 50 |

Results come from 16 distinct prompts, each with 16 seeds per cell. The compact-minus-snapshot change in context-limited outputs was +0.98 points (−3.12 to +5.08). Using the separate same-node V2 plain control, DSpark snapshots scored +1.76 points relative to the mean of the two plain masked repeats (−3.91 to +7.03). The statistic scores the last literal boxed integer in the complete decoded output. Equivalent expressions and formatting may receive no credit, and a box can appear in intermediate reasoning. These checks do not measure the production reward or token-distribution equivalence. [Scoring protocol](../../../experiments/chonk-rollout/answer-check/README.md) · [All cells, contrasts and request hashes](comparison.json)

Transfer job 4065777 decoded 16 cells with the original Chonk tokenizer and checked the hashes of the inputs. All scoring ran on CPU and took 27 seconds. The complete per-prompt counts and checksums remain at `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/chonk-v02-answer-check-20261129/job-4065777`. Transfer jobs 4065689 and 4065730 exited before scoring because of the interpreter on the x86 transfer node. Job 4065735 verified the corrected scorer on four available cells. [Archive manifest](remote-manifest.sha256)
