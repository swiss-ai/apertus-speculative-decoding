# Chonk fixed-batch execution at k=3

Compact replay finished faster in both repeats at one request per GPU. At four, sixteen and thirty-two requests per GPU, the first pass favored compact and the second favored snapshots by 2.1–2.5%. This diagnostic provides no repeatable full-model advantage for switching to snapshots as the rollout drains.

![Fixed-length group time and paired change by requests per GPU](timing.png)

Each request used the same complete, 121-token development prompt, sampled 256 output tokens at T=1 and applied the 120-token mask. The client routed each request to its assigned GPU and disabled early stopping. All four GPUs reached the intended active batch in all 16 timing cells and no preemptions occurred. The two variants used the same Triton KDA core family, Chonk v0.2 checkpoint, full-set DSpark drafter, fixed k=3 and 16 GiB cache per GPU. The snapshot deployment ran first, followed by compact, on the same four GH200s. Both swept 1→4→16→32 and then reversed that order. These are short grouped measurements, with startup order and scheduling still able to affect timing.

| Requests per GPU | Snapshot, first / second (s) | Compact, first / second (s) | Time saved by compact, first / second |
|---:|---:|---:|---:|
| 1 | 1.873 / 1.831 | 1.721 / 1.719 | 8.1% / 6.1% |
| 4 | 3.128 / 2.462 | 2.608 / 2.513 | 16.6% / −2.1% |
| 16 | 4.274 / 3.527 | 3.983 / 3.603 | 6.8% / −2.2% |
| 32 | 5.282 / 4.629 | 4.838 / 4.743 | 8.4% / −2.5% |

Fixed output lengths remove one source of rollout variation. Sampled token identities and the number of verification steps can still change. At one request per GPU, the snapshot rounds accepted 1.395 and 1.317 draft tokens per proposal. Compact accepted 1.515 in each. At 32, the corresponding pairs were 1.344/1.331 and 1.354/1.367. The wall times therefore include differences in acceptance.

Separate CUPTI traces were collected at loads 1 and 32 for four engine iterations after twelve skipped iterations. At load 1, median worker kernel time summed across the trace was 1.037 ms for the snapshot KDA kernel, versus 1.065 ms for compact verification plus 0.301 ms for commit. At load 32 the corresponding times were 11.129 ms versus 7.971 + 5.453 ms. These totals describe kernels within a worker and can overlap with other work. Production group duration also depends on admission, the number of verification steps, and the final request's queue and generation times. [Per-rank kernel totals, counters and request timings](summary.json) · [Earlier isolated hardware-counter study](../../../docs/kda-recovery-timings.md)

Job 4065786 ran on nid006263 for 1,017 s with four GH200s, or 1.130 GPU-hours, at source `201413e757089130816b53eaa353f940f8813ba4`. All 16 timing cells and four profiler cells passed the output length and mask checks. The protected archive, including original requests and sixteen worker traces, is `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/chonk-v02-fixed-admitted-20261129/job-4065786`. Its manifest SHA-256 is `4e2612b55abe5ccc423b0c52064d0d9fec0bd0e43d0f57a1fcf11cd7443dc7f7`. [Archive checksums](remote-manifest.sha256) · [Slurm accounting](accounting.psv) · [Protocol](../../../experiments/chonk-rollout/compact-v028/fixed-admitted.md)
