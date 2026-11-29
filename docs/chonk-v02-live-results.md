# Chonk v0.2 masked rollout measurements

## Workload and decision rule

Each cell offers 16 prompts from round six of the DAPO proxy with 16 concurrent samples per prompt to four GH200s. It uses the 16k Chonk v0.2 target at iteration 18,315 and the November 24 full-data DSpark drafter at k=3. The client fixes T=1, top-p=1, stop token, seed per request and tokenizer. Masked cells prohibit the same 120 round-trip-verified token IDs. Before every full cell, a canary verifies that adding its first greedy token to the ban list suppresses it. A short sampled probe also checks for forbidden IDs. [Client and server provenance](../results/chonk/v02-live-20261129)

Group time runs from the client barrier opening to the final completed request. Client TTFT includes dispatch, admission, prefill and generation of the first token. Generation below starts at receipt of that token. The per-request queue duration comes from the server. The campaign requires a measured 10% held-out group-time improvement beyond tuned compact replay with adaptive draft length, passing sampling correctness and run variation before advancing an online policy. This repeated single group measures an engineering operating point. [Campaign decision rule](chonk-rollout-decision.md)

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
| 4065528 | `2786fc7af8e11f2aac0e31b0fbd053d49cc2dbd0` | nid006871 | Two snapshot rounds and the plain/snapshot greedy probes completed. Compact failed at startup. |
| 4065690 | `e96c8f13947f6b7c1d1c3fb5b2905987097ccbe2` | nid006212 | Compact initialization failed. |

The compact-first retry 4065690 used four GPUs for 375 s (0.4167 GPU-hours). The runtime reached a missing layer-name field in the KDA metadata builder during startup. This attempt contributed zero measured requests. The archive includes a SHA-checked copy of the previous allocation’s plain greedy capture. [Timing and SHA records](../results/chonk/v02-live-20261129/fixed-allocation-4065690.json) · [Archive digests](../results/chonk/v02-live-20261129/4065690-manifest.sha256)

The three initial GPU allocations used four GPUs for 8 s (native image import 4065409), 184 s (home-cache error 4065459), and 99 s (cancelled startup 4065490), totaling 0.3233 GPU-hours. Pending cancellations 4065389 and 4065472 acquired zero GPUs. The first 16 GiB deployment used 1.9022 GPU-hours, including its failed compact startup. CPU staging, image construction and transfer-only archive jobs are recorded separately.
