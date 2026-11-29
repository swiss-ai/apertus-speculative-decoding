# How much can earlier first tokens shorten the historical v0.2 rounds?

With the full-set DSpark drafter at k=3, reducing every request’s measured time to first token (TTFT) by 25% would shorten the slowest of eight historical rounds from **372.75 to 324.17 s**, a **13.0%** saving. Under the same change, the median round moves from 253.90 to 252.60 s. These are projections that hold arrivals and generation times fixed. All 8,192 requests in the four high-thinking arms completed, and the original timestamps recover all 32 reported round durations. [Timing records](../results/chonk/v02-trace-headroom-20261129/request-timings.csv) · [Scenarios](../results/chonk/v02-trace-headroom-20261129/scenarios.csv)

![Reduction in the slowest Chonk round as client time to first token shrinks](../results/chonk/v02-trace-headroom-20261129/ttft-headroom.png)

| Chonk v0.2 arm | Measured slowest round | Projected saving at 25% TTFT relief | At 50% | At 100% | TTFT relief needed for 10% off this historical arm |
|---|---:|---:|---:|---:|---:|
| Full-set v0.2 drafter, k=3 | 372.75 s | 13.04% | 17.87% | 22.72% | 19.18% |
| Quarter-set v0.2 drafter, k=3 | 411.46 s | 8.30% | 13.19% | 22.97% | 33.70% |
| Older v0.1 drafter, k=3 | 419.39 s | 4.17% | 8.33% | 16.67% | 60.00% |
| Plain | 445.26 s | 0.056% | 0.103% | 0.146% | Unreachable |

**Three requests limit the full-set arm.** Zero-indexed round 6 remains the slowest at every tested relief fraction and throughout the exact sensitivity curve. Prompt 111 sample 15 (194.36 s to first token) determines round time until 26.39% relief. Prompt 110 sample 13 (64.91 s) takes over, then prompt 109 sample 7 (1.38 s) limits further gains above 77.36%. If only each round’s original last finisher could be advanced, even removing its entire TTFT in all eight rounds would save at most 7.58% on the slowest. Follow several near-last requests when instrumenting the live run. [All limiting requests and switch points](../results/chonk/v02-trace-headroom-20261129/critical-path.json)

In the quarter-set arm, prompt 111 sample 9 takes over from sample 14 after just 9.40% relief. The earlier estimate from the published chart put a 14% ceiling on the saving from 25% TTFT relief. The complete traces narrow the projected saving to 8.30%. The older drafter retains its original limiting request throughout. [Earlier chart-only sensitivity](chonk-final-request-wait.md)

The recorded server counters sum to 713 preemptions under the full-set drafter, 734 under the quarter-set drafter, 704 under the older drafter and zero under plain decoding. TTFT includes client and network overhead, scheduling, prefill and the first decoding step. These counts cannot assign any particular part of TTFT to admission. The archived plain run masked forbidden IDs and speculative runs accepted requests without that mask. Changes in admission can also alter generation time and sampled continuations. The paper still requires live, matched, equal-memory evidence against tuned compact replay with adaptive draft length. [Chonk decision packet](chonk-rollout-decision.md)

## Reconstruction

For each of the 256 requests, the source records client-monotonic dispatch, first nonempty streamed content and final completion. The source client also records the round wall time and the final request’s completion offset from the common round start (`drain_s["100"]`). Recover the round origin as the latest raw end timestamp minus that offset. Keep the difference between wall time and the final completion offset as fixed client closing overhead. The maximum dispatch spread across all 32 rounds was 83 ms, and the largest closing overhead was 1.3 ms.

For a relief fraction *f*, each candidate round time is its original completion offset plus the closing overhead minus *f* times that request’s TTFT. Take the maximum over all requests and rounds. The upper envelope of these lines identifies exact switches between limiting requests. The script checks every switch and each segment midpoint against a direct scan. The 10% column uses the historical arm’s own wall time. The exploratory sensitivity introduced no numerical pass criterion. [Source hashes](../results/chonk/v02-trace-headroom-20261129/source-sha256.json) · [Job and reproduction details](../results/chonk/v02-trace-headroom-20261129/provenance.json)

Recreate the numeric archive with the group-readable handover on Clariden. The plotting command uses NumPy and Matplotlib. The transfer nodes use their native system Python.

```bash
/usr/bin/python3 experiments/chonk-rollout/trace_headroom.py "$HANDOVER" "$NEW_OUTPUT"
python3 experiments/chonk-rollout/plot_trace_headroom.py "$NEW_OUTPUT/request-timings.csv" "$NEW_OUTPUT/ttft-headroom.png"
```
