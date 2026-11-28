# When does a P/D decode instance become compute-bound under speculation?

Question (Yu, 2026-11-20 huddle): with prefill disaggregated, the decode GPU
only verifies drafts, so at what concurrency does speculative decoding stop
paying for itself because the decode GPU runs out of compute?

## Setup

One GH200 node, job 4004291 (branch `experiment/pd-decode-compute-bound`,
spec `experiments/pd-decode-compute-bound/sweep.yaml`). Apertus 1.5 8B,
DSpark e10 thinking-off at k = 1, 3, 7 and plain, each both colocated (1 GPU)
and P/D (1 prefill + 1 decode GPU, NIXL 1.5.0). Yu's held-out OPB prompts,
closed loop at C = 1..512 (≥64 requests, 4 per slot). Every server exports
vLLM's analytic FLOP/byte counters (`--enable-mfu-metrics`), and nsys
GPU-metrics sampling (no CUDA tracing) recorded SM/tensor/DRAM activity of
every GPU for the whole job (`SWEEP_GPU_METRICS=1`,
`apertus_bench.gpu_metrics`). EAGLE e10 was planned but its head on scratch
was purged. 63 cells, 0 failed requests; the repeat plain arm is within ±1%.

Raw record: `results/8b/sweeps/sweep-20261122T173715Z/` (tables and chart in
`report/`; `requests.jsonl` files and nsys reports stay on Clariden scratch,
hashed in `kept-on-scratch.sha256`). Smoke: `results/8b/sweeps/smoke-20261122T172706Z/`.

## Result

![speedup and decode tensor activity](../results/8b/sweeps/sweep-20261122T173715Z/report/crossover.png)

Throughput over plain of the same layout:

| C | colo k1 | colo k3 | colo k7 | P/D k1 | P/D k3 | P/D k7 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.45 | 2.41 | 3.41 | 1.44 | 2.40 | 3.28 |
| 32 | 1.31 | 1.92 | 2.03 | 1.35 | 2.03 | 2.23 |
| 128 | 1.22 | 1.37 | 1.25 | 1.23 | 1.43 | 1.30 |
| 256 | 1.15 | 1.24 | 1.10 | 1.14 | 1.22 | 1.14 |
| 512 | 1.09 | 1.19 | 1.08 | **0.28** | **0.39** | **0.65** |

- **The decode GPU does become compute-bound, gradually, and speculation
  still wins up to C = 256.** On the P/D decode GPU, nsys Tensor Active
  rises from ~2% (C = 1) to 55–66% at 250–740 verified tokens per step, while
  DRAM read falls from ~65% to ~25%; vLLM's FLOP estimate goes from ~1% to
  ~30–38% of BF16 peak. The k = 7 advantage over k = 3 is gone by C = 64
  (both 1.73x), and every k shrinks to 1.14–1.22x at C = 256. The same
  pattern holds colocated, where prefill shares the GPU.
- **P/D speculation beats colocated speculation at moderate-to-high load**:
  at C = 256 P/D k3 serves 11.4k tok/s vs 9.6k colocated (two GPUs vs one, so
  not per-GPU efficiency); P/D plain also gains (9.4k vs 7.8k).
- **The P/D cliff at C = 512 is KV capacity, not compute.** The drafter's KV
  shrinks the decode pool from 470k to 343k tokens; at C = 512 it fills
  (100% usage, 62 s above 90%), with 7,628 preemptions, ~267 requests
  waiting and p50 TTFT of 23 s. Plain P/D at C = 512 has no preemptions.
  Colocated speculation fills the same 343k pool at C = 512 too, but with
  289 preemptions instead of 7,628 and keeps 1.19x. Why P/D preempts 25x more
  (likely: requests arrive from the prefill GPU with their prompt KV and a
  preempted one is recomputed on the decode GPU) is not verified. Interpolated
  crossovers (speedup = 1) are at C ≈ 286 (k1), 307 (k3), 312 (k7), but they
  are set by this cliff.
- The earlier P/D HTTP 500 / ReadError failures at high C did not recur with
  the servers' idle keep-alive raised to 300 s (`VLLM_HTTP_TIMEOUT_KEEP_ALIVE`).

## Caveats

One job, one node, one workload (OPB held-out, ~563 prompt / ~480 output
tokens); between-job spread on this harness is up to ~6%. vLLM's FLOP/byte
counters are analytic estimates; nsys "Tensor Active" is the fraction of
cycles the tensor pipes are busy, not FLOP efficiency. The C = 512 P/D result
depends on the decode instance's KV budget (gpu-memory-utilization 0.8); a
larger budget or an admission cap at the proxy would move the cliff.

## Reproduce

```
SWEEP_GPU_METRICS=1 NSYS=<nsys 2025.6.3> SWEEP_PARTITION=normal SWEEP_TIME=03:00:00 \
  serving/node-sweep.sh experiments/pd-decode-compute-bound/sweep.yaml
python3 experiments/pd-decode-compute-bound/report.py SWEEP_DIR OUT_DIR
```

## Request latency distributions

All nine recorded arms had chunked prefill enabled with a 16,384-token batch limit. Both worker roles logged it in each P/D arm. Each figure shows the request-level empirical CDF at every recorded concurrency. The plain colocated repeat has its own curve. A request contributes to TPOT when it has at least two output tokens. The 63 cells contain 38,016 successful requests. Counts and the 50th, 95th and 99th percentiles of all three metrics match the original cell summaries. [TTFT](../results/8b/pd-cdf/analysis-20261128/ttft-cdf.png) · [TPOT](../results/8b/pd-cdf/analysis-20261128/tpot-cdf.png) · [End-to-end latency](../results/8b/pd-cdf/analysis-20261128/e2e-cdf.png)

At C=512 the P/D k3 95th percentile is 49.2 s to first token, 248 ms per output token and 150.2 s end to end. P/D plain gives 28.9 s, 36.2 ms and 47.6 s. Colocated k3 gives 11.8 s, 54.0 ms and 42.6 s. The preemption and queue measurements above explain why mixing the C=512 samples with lower loads would obscure the decode-compute comparison.

On November 28, transfer job 4059362 archived the original request logs in `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/pd-4004291-requests-20261128/requests.tar.gz`. The archive reader verified each member against the original scratch manifest. Transfer job 4059358 stopped before archiving because its default Python executable targeted a different CPU architecture. The derived CSV contains only arm, concurrency, success and timings. [Archive and CSV SHA-256](../results/8b/pd-cdf/analysis-20261128/SHA256SUMS) · [Original per-file digests](../results/8b/sweeps/sweep-20261122T173715Z/kept-on-scratch.sha256)

```bash
python experiments/pd-decode-compute-bound/latency-cdf.py \
  results/8b/sweeps/sweep-20261122T173715Z \
  results/8b/pd-cdf/analysis-20261128/latencies.csv.gz NEW_REPORT_DIR
```

### Fixed-length follow-up on the GPU

For the next deployment, use pre-tokenized, distinct prompts of exactly 100, 512 and 2,048 tokens. Request exactly 256 output tokens per sequence with EOS stopping disabled, greedy sampling, the same template, image and memory fraction. Record the input IDs' digest and observed prompt and completion counts. Compare plain and k=1,3,7 within each layout and prompt length. Repeat deployments in rotated order and retain the plain repeat. Start at C=1 and sweep the observed crossover range, including 32, 64, 128, 256 and 512 where capacity permits.

For each fixed batch, finish prefill, transfer all required KV blocks to the decode worker, and wait at a barrier before releasing the first decode iteration. On that worker log the request IDs, acknowledged transfer and allocated block IDs/counts. Verify occupancy and zero outstanding transfers, queued prefills, preemptions and recomputes throughout the timed window. If a batch cannot fit, record its admission and measure it in the capacity sweep. Time decode with worker CUDA events between barrier release and the last output, and record wall time separately. Retain nsys tensor activity and DRAM bandwidth over this interval, accepted tokens and verified positions per iteration, TTFT including transfer, aggregate throughput and per-request TPOT. This yields a fixed-residency decode comparison alongside the existing offered-load curves.
