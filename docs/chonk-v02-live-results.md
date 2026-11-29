# Chonk v0.2 masked rollout measurements

At a fixed **16 GiB cache limit per GPU**, compact KDA replay finished the same 256-request Chonk group **22.60% and 28.08% sooner** than snapshots across two T=1 repeats. Queueing disappeared from the one-second scrapes under compact replay. The strict greedy token-parity gate failed, including disagreements between repetitions of the same backend. These timings support an engineering baseline. Sampling correctness, a held-out workload and the marginal gain over tuned adaptive replay remain open for the paper.

Three additional development groups on a fresh node tested how widely that timing result held. Compact finished 2.23%, 5.18% and 3.52% sooner, a 3.61% reduction in summed group time across the three groups. On these 48 distinct prompts, snapshots and compact scored 496/768 and 499/768 under the pinned claim-frame recipe. The compact-minus-snapshot difference was +0.39 percentage points (95% paired prompt interval −2.86 to +3.91). The report below details the original selected group. [All five timing comparisons and decision](chonk-rollout-decision.md) · [Independent quality and raw receipts](../results/chonk/v02-claim-score-20261129/README.md)

![Measured group times by mask, model runner and fixed-memory verifier](../results/chonk/v02-live-20261129/group-times.png)

## Workload and decision rule

Each cell offers 16 prompts from round six of the DAPO proxy with 16 concurrent samples per prompt to four GH200s. It uses the 16k Chonk v0.2 target at iteration 18,315 and the November 24 full-data DSpark drafter at k=3. The client fixes T=1, top-p=1, stop token, seed per request and tokenizer. Masked cells prohibit the same 120 round-trip-verified token IDs. Before every full cell, a canary verifies that adding its first greedy token to the ban list suppresses it. A short sampled probe also checks for forbidden IDs. [Client and server provenance](../results/chonk/v02-live-20261129)

Group time runs from the client barrier opening to the final completed request. Client TTFT includes dispatch, admission, prefill and generation of the first token. Generation below starts at receipt of that token. The per-request queue duration comes from the server. The campaign requires a measured 10% held-out group-time improvement beyond tuned compact replay with adaptive draft length, passing sampling correctness and run variation before advancing an online policy. This repeated single group measures an engineering operating point. [Campaign decision rule](chonk-rollout-decision.md)

## Same-node fixed-memory comparison

The final run deployed compact replay first and snapshots second on `nid005423`. Both used the same patched KDA kernel, pinned container, target, drafter, cache-byte limit (17,179,869,184), fixed k=3 and random seeds. The server commands differ only by `--use-replayssm`. Each server ran two consecutive repetitions after the short greedy probes. All 1,024 requests returned successfully and all four mask positive controls passed. The strict greedy comparison uses the original hash-verified plain control on `nid006871` and both same-node speculative backends. [Final four measured cells and controls](../results/chonk/v02-live-20261129/fixed-same-node-4065749.json)

| Paired repeat | Snapshot seconds | Compact seconds | Seconds saved | Group-time reduction | Snapshot / compact generated tokens | Snapshot / compact tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| First | 346.76 | 268.38 | 78.38 | 22.60% | 2,312,154 / 2,233,232 | 6,668 / 8,321 |
| Second | 383.15 | 275.56 | 107.59 | 28.08% | 2,406,211 / 2,375,082 | 6,280 / 8,619 |

Compact emitted 3.41% and 1.29% fewer tokens, while token throughput increased 24.79% and 37.24%. Same-mode group times differed by 10.50% for snapshots and 2.68% for compact. Each pair reuses a single historically slow prompt group, and the deployment order was fixed. The paired values describe the two observed rollouts.

The configured cache capacity rose from 319,580 to 395,384 tokens per GPU (+23.72%) at the identical byte cap. Each snapshot engine reached 54 running, with per-rank queue maxima of 13–17. Compact reached 64 running on each engine and every observed queue was zero. Before any client completion the node reached 216 running with snapshots and 256 with compact. Sampled device-wide memory peaks over the whole deployment were 89,897–90,651 MiB for snapshots and 89,963–89,970 MiB for compact, including startup.

| Deployment and repeat | Last prompt/sample | Last TTFT | Last server queue | Last generation | First scrape of final all-queues-empty stretch | Node ≤1 running | Node ≤4 running |
|---|---|---:|---:|---:|---:|---:|---:|
| Snapshot 1 | 111/10 | 148.26 s | 146.63 s | 198.47 s | 187.13 s | 3.60 s | 20.07 s |
| Snapshot 2 | 111/13 | 195.42 s | 193.86 s | 187.70 s | 200.52 s | 3.60 s | 12.86 s |
| Compact 1 | 107/2 | 1.37 s | 0.020 ms | 266.99 s | 0.82 s (first scrape) | 3.60 s | 4.63 s |
| Compact 2 | 107/12 | 1.45 s | 0.024 ms | 274.09 s | 0.94 s (first scrape) | 4.63 s | 7.72 s |

| Deployment and repeat | Any engine running 1–4 | All nonidle engines ≤4, no queue | All nonidle engines ≤8, no queue | All nonidle engines ≤16, no queue | Covered time |
|---|---:|---:|---:|---:|---:|
| Snapshot 1 | 64.35 s | 45.82 s | 62.29 s | 96.27 s | 344.87 s |
| Snapshot 2 | 68.45 s | 12.86 s | 73.57 s | 115.80 s | 381.92 s |
| Compact 1 | 24.21 s | 9.78 s | 25.24 s | 42.75 s | 266.53 s |
| Compact 2 | 20.08 s | 12.87 s | 20.08 s | 33.47 s | 273.74 s |

The per-engine estimates require at least one running request at both ends of each interval, and discard all-idle endpoint scrapes. Estimates with the no-queue condition additionally require all four waiting gauges to be zero. Rank imbalance can allow one engine to thin out while another is busy. These durations measure the observed regimes. Estimating a policy gain requires timing both execution paths at the same admitted work and testing the policy online.

At T=0, snapshot versus compact agreed on all 64 generated IDs for 9/16 prompts in each same-repeat pairing. Among next-token decisions on still-identical contexts, 789/796 and 702/709 agreed. Every one of the seven first splits in both comparisons retained the same top-two token set. Compact agreed with itself on 8/16 full continuations and 691/699 same-context decisions, including the same top-two set at all eight first splits. These short greedy checks do not assess the distribution of T=1 output. See the common-prefix counts, split positions and top-two log-probability gaps in the aggregate. [Greedy and sampled results](../results/chonk/v02-live-20261129/fixed-same-node-4065749.json)

The pinned RL recipe awards credit for a correct value in the dedicated claim frame and gives length-limited outputs zero credit. Applied offline to these rollouts, snapshots scored 261/512 (50.98%) and compact scored 252/512 (49.22%). The compact-minus-snapshot difference was **−1.76 percentage points**, with a paired 95% prompt-bootstrap interval of **−5.66 to +2.15**. The earlier last-boxed-integer check counted 291/512 and 268/512, a difference of −4.49 points (−9.57 to +0.39). Giving credit only for a correct boxed value and a natural stop, across all draws, gave −4.10 points (−8.98 to +0.39). These are results on 16 selected development prompts. [Pinned grading recipe and structured result](../results/chonk/v02-claim-score-20261129/README.md) · [Boxed-integer diagnostic](../results/chonk/v02-boxed-answers-20261129/README.md)

## Mask and model-runner controls

On the same node and V2 model runner, masked plain took **455.10 s** and masked DSpark k=3 took **396.50 s**. DSpark finished this one group **12.88% sooner** (1.148× speedup). It generated 2,290,461 tokens against 2,412,000 for plain. Throughput rose from 5,300 to 5,777 tokens/s, a 9.00% increase. Plain's critical request spent 1.69 s waiting for its first token, effectively zero in the server queue, then 453.38 s generating. DSpark's critical request spent 207.24 s before the first token, including 205.78 s in the queue, followed by 189.23 s of generation. The clients received first tokens on 256 plain requests and 212 DSpark requests before their first completions. The earliest streamed token is a client measurement of a running request. [V2 runner control](../results/chonk/v02-live-20261129/v2-runner-control-4065679.json)

| Runner and deployment | First masked seconds | Unmasked seconds | Second masked seconds | Masked tokens/s, first / second | Unmasked tokens/s |
|---|---:|---:|---:|---:|---:|
| Default plain, legacy runner | 958.87 | 456.18 | 970.17 | 2,481 / 2,514 | 5,380 |
| Default DSpark, V2 runner | 358.87 | 377.57 | 386.78 | 6,489 / 6,220 | 6,443 |
| V2 plain in runner-control job | 455.10 | 445.11 | 456.05 | 5,300 / 5,377 | 5,322 |
| V2 DSpark in runner-control job | 396.50 | — | — | 5,777 / — | — |

The legacy plain runner took 2.10–2.13× as long with the mask applied. On V2 plain the mask-on repeats took 2.24–2.46% longer while throughput stayed within about 1.1% of the unmasked value. The first deployment's 2.67× and 2.51× masked DSpark speedups therefore combine the runner change with speculative decoding. The V2 control enables the same runner on both backends, verifies it in the worker logs and compares its own first masked cells on one node. All ten full-round cells in the two deployments passed the mask canary and completed every request. Every cell emitted zero forbidden IDs, including the three unmasked rounds. [Default-runner cells](../results/chonk/v02-live-20261129/default-runners-4065492.json) · [V2-controlled cells](../results/chonk/v02-live-20261129/v2-runner-control-4065679.json)

## First 16 GiB deployment

The first deployment completed both snapshot repeats on `nid006871`. The compact server failed its prefill classification during startup before it returned any matched request. The following observations characterize snapshots under the same allocation and seed list. [Reduced results](../results/chonk/v02-live-20261129/fixed-allocation-4065528.json)

| Masked snapshot repeat | Group seconds | Tokens/s | Last prompt/sample | Last TTFT seconds | Last server queue seconds | Last generation seconds |
|---|---:|---:|---:|---:|---:|---:|
| First | 357.18 | 6,620 | 111/11 | 186.86 | 185.46 | 170.29 |
| Second | 378.03 | 6,232 | 111/4 | 209.14 | 207.65 | 168.86 |

Both rounds completed 256/256 requests with zero forbidden outputs. Each engine reached 54 running and the node reached 216 before the first client completion. The second round lasted 5.84% longer while producing 0.37% fewer tokens. Twenty-one request pairs produced equal-length outputs and zero pairs produced identical complete continuations. The two 64-token greedy repeats agreed on 9/16 prompts for plain and 10/16 for snapshots. Plain versus snapshot agreed on 8–12/16 across the four repeat pairings. Per-position margins for the first split and within-backend repeat comparisons are recorded in the numeric archive.

| Snapshot repeat | Last nonempty queue observed | First scrape of final all-queues-empty stretch | Seconds at ≤1 running | Seconds at ≤4 running | Covered time |
|---|---:|---:|---:|---:|---:|
| First | 197.96 s | 198.98 s | 1.54 s | 7.71 s | 355.49 s |
| Second | 215.36 s | 216.39 s | 16.96 s | 31.35 s | 376.76 s |

The scheduler sampler reads all four running and waiting gauges on the client's monotonic clock. Durations use the midpoint between consecutive observations to locate crossings, and exclude intervals with a missing scrape, a gap longer than three seconds, or outside the first/last complete scrapes. The largest gaps in these two rounds were 1.50 and 1.16 seconds. Gauges report request counts and give no per-request identities. The measured time in the thin tail describes this deployment and workload. [Reducer](../experiments/chonk-rollout/reduce_live.py)

## Protected evidence

Clariden's private project store holds raw client requests and outputs, the prompt manifest, forbidden-token canaries, full server and Slurm logs, checkpoints' file hashes, exact launch scripts, source overlays, package versions, GPU telemetry and scheduler scrapes. Read from `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/chonk-v02-live-20261129`. Verify the per-allocation `SHA256SUMS` and the paths in this directory's digest files. [Setup and earlier attempts](../results/chonk/v02-live-20261129/setup-manifests.sha256) · [First 16 GiB deployment](../results/chonk/v02-live-20261129/4065528-manifest.sha256)

The ARM64 container's SquashFS SHA-256 is `088fd67128e36a6635bf2c29b3dbfffdc1f63ca2ee685fdf3b399baa37235e5c`. The source OCI digest is `sha256:2a7cde230b59f3ce6cab33dd245ba6bee41aa87b38c9fe84f966ff24016813ce`. The image's private project-store provenance is in sibling `chonk-v02-arm64-image-provenance-20261129`, manifest `f017b48acbc4d859351b71464f3b58ea84abe048f1dcfb6f5c9094e46e76fbe1`.

| Allocation | Immutable launch commit | Node | Outcome |
|---|---|---|---|
| 4065492 | `9691251524b65d0e10f8b2eac8d995a492189ff0` | nid007660 | Default runner, all six full rounds. |
| 4065679 | `e5beb8fe0ca28b578380c805e6a14b4b8c0492dd` | nid007273 | V2 runner control, all four full rounds. |
| 4065749 | `a4536d6af87c7018bfce93435f45eeba96f04663` | nid005423 | All four matched fixed-byte timing cells. Strict greedy gate failed. |
| 4065528 | `2786fc7af8e11f2aac0e31b0fbd053d49cc2dbd0` | nid006871 | Two snapshot rounds and the plain/snapshot greedy probes completed. Compact failed at startup. |
| 4065690 | `e96c8f13947f6b7c1d1c3fb5b2905987097ccbe2` | nid006212 | Compact initialization failed. |

The compact-first retry 4065690 used four GPUs for 375 s (0.4167 GPU-hours). The runtime reached a missing layer-name field in the KDA metadata builder during startup. This attempt contributed zero measured requests. The archive includes a SHA-checked copy of the previous allocation’s plain greedy capture. [Timing and SHA records](../results/chonk/v02-live-20261129/fixed-allocation-4065690.json) · [Archive digests](../results/chonk/v02-live-20261129/4065690-manifest.sha256)

The whole-round deployments and their earlier attempts consumed **12.0844 GPU-hours** (43,504 allocated GPU-seconds). The main successful allocations accounted for 4.6300 GPU-hours on the original runners, 2.5544 for the V2 control and 2.2578 for the final verifier comparison. Sixteen full rounds across the four data-producing allocations yielded 4,096 successful records on the repeated group. All mask controls passed. The fixed-depth, serial-correctness and admission studies have independent allocation records. [Whole-round Slurm records](../results/chonk/v02-live-20261129/whole-round-slurm.psv)

The three initial GPU allocations used four GPUs for 8 s (native image import 4065409), 184 s (home-cache error 4065459), and 99 s (cancelled startup 4065490), totaling 0.3233 GPU-hours. Pending cancellations 4065389 and 4065472 acquired zero GPUs. The first 16 GiB deployment used 1.9022 GPU-hours, including its failed compact startup. CPU staging, image construction and transfer-only archive jobs are recorded separately.

## Reproduction

Use the group-store raw archive for each Slurm ID. Extract its `raw.tar.gz` to a private working directory. For 4065749 also extract `referenced-plain.tar.gz` to a separate directory. The reducer verifies those three externally referenced plain files against the pinned hashes. Its JSON output contains timings, output lengths, counts, file digests and diagnostic numbers. Raw prompts, generated IDs and token alternatives remain in the protected archive. [Reduction script](../experiments/chonk-rollout/reduce_live.py) · [Archival launcher](../experiments/chonk-rollout/archive_live.sbatch) · [Figure script](../experiments/chonk-rollout/plot_live.py)

```sh
python3 experiments/chonk-rollout/reduce_live.py "$WORK/run-4065492" "$NEW/default.json" --mode baseline
python3 experiments/chonk-rollout/reduce_live.py "$WORK/run-4065679" "$NEW/v2.json" --mode runner-control
python3 experiments/chonk-rollout/reduce_live.py "$WORK/run-4065749" "$NEW/fixed.json" --mode replay --plain-reference "$WORK/plain-reference"
python3 experiments/chonk-rollout/plot_live.py "$NEW/default.json" "$NEW/fixed.json" "$NEW/group-times.png" --runner-control "$NEW/v2.json"
```
