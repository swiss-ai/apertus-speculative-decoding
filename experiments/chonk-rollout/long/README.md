# Longer fixed draft windows on Chonk v0.2

Test whether longer compact replay windows retain admission headroom and improve the time to finish a complete masked DAPO development group. Use compact k=3 as the engineering baseline, with matched snapshot and compact arms at k=5 and k=7. Compact replay should admit more requests at the same cache budget. Longer windows may increase accepted tokens per draft and may cost more at a fixed admitted load. Evaluate group times alongside output length, tail latency, acceptance and recipe-matched answer quality. [Existing baseline and campaign decision rule](../../../docs/chonk-rollout-decision.md)

Every arm uses the same Chonk v0.2 iteration 18,315 target, November 24 full-data DSpark drafter, pinned ARM64 vLLM 0.28 image and matched KDA backend. Use BF16 compute, FP8 attention KV, a 16 GiB cache budget per GPU, TP1 / DP4 / EP4, V2, a 16,384-token context and prefix caching disabled. Adaptive verification is explicitly disabled. A block deploys all five arms consecutively on one four-GH200 node.

## Smoke and fixed-work validation

Submit `smoke` from the committed serving checkout with the absolute Clariden path to the previously verified Enroot EDF and the completed checkpoint-stage job. Include an image-stage dependency if needed. The allocation checks the pinned image and input digests, trained prefix and commit behavior at k=5 and k=7, each arm's cache layout and server startup, and the live configured verification depth. It captures two short masked greedy passes on 16 development prompts per arm.

Each arm completes two 256-output-token comparisons at 1 and 16 requests per GPU, reversing the load order for the second repeat. Each timed window must observe the full requested load on four engines. The 35-second forced-rank admission probe follows, offering 64 requests per GPU with round 6's prompt IDs and natural stop conditions. It must observe a simultaneous full offer in the first ten seconds before the first completion. These explicit-rank workloads isolate admitted decode and initial admission.

```bash
runner=experiments/chonk-rollout/long/submit.sh
bash "$runner" "$EDF" smoke "$STAGE_JOB"
```

The `serial` block captures two repeats on rank 0 with the same short prompts, the plain target and all five speculative arms. It uses the checkpoint-stage dependency. Compare full-model scores on matching prefixes and keep these checks separate from timing the complete serving groups.

```bash
bash "$runner" "$EDF" serial "$STAGE_JOB"
```

## Complete DAPO development groups

Submit one block at a time with the verified smoke job ID. Full jobs check that the smoke reached its completion marker at the same commit and EDF. The second slow-round block reverses the first arm order. The remaining development groups use rotated orders.

| Block | Round | Repeat | Arm order |
| --- | --- | --- | --- |
| `round-6-r0` | 6 | 0 | compact k=3, snapshot k=5, compact k=5, snapshot k=7, compact k=7 |
| `round-6-r1` | 6 | 1 | compact k=7, snapshot k=7, compact k=5, snapshot k=5, compact k=3 |
| `round-0-r0` | 0 | 0 | snapshot k=5, compact k=5, snapshot k=7, compact k=7, compact k=3 |
| `round-2-r0` | 2 | 0 | compact k=5, snapshot k=7, compact k=7, compact k=3, snapshot k=5 |
| `round-4-r0` | 4 | 0 | snapshot k=7, compact k=7, compact k=3, snapshot k=5, compact k=5 |

Each measured cell warms the server with short greedy continuations. Then the client offers all 256 requests in prompt-major order through the same frontend without forcing rank assignment. Each prompt gets 16 samples with stable seeds, T=1, top-p=1, the 120-token mask, the natural stop token and a cap of 16,384 minus prompt length. The timer ends at the last complete stream. A positive mask control, all 256 complete streams with exact token IDs and server timings, zero forbidden tokens and a reconciled live depth histogram are required. Wait for the Prometheus counters to flush after timing. Distinct rounds share the same workload manifest, with independent deployment repeats for round 6.

```bash
bash "$runner" "$EDF" round-6-r0 "$SMOKE_JOB"
bash "$runner" "$EDF" round-6-r1 "$SMOKE_JOB"
bash "$runner" "$EDF" round-0-r0 "$SMOKE_JOB"
bash "$runner" "$EDF" round-2-r0 "$SMOKE_JOB"
bash "$runner" "$EDF" round-4-r0 "$SMOKE_JOB"
```

Both phases use `d_research_serving` / `preemptable`. A duplicate invocation prints the recorded job ID. For a known terminal failure, give its ID as the optional fourth argument to request a fresh allocation with a new run directory.

After preemption, retry the entire matched block on one node. Use `debug` when the full block fits the 90-minute limit, or `normal` for a two-hour allocation. If the controller has moved on, pin the retry to the original source revision so it can reuse the existing smoke result. Give the terminal job ID for that block as the fourth argument.

```bash
CHONK_LONG_PARTITION=debug CHONK_LONG_SOURCE="$SERVING_SHA" \
    bash "$runner" "$EDF" round-6-r0 "$SMOKE_JOB" "$PREEMPTED_JOB"
```

## Raw records

Each allocation writes `/iopsstor/scratch/cscs/$USER/chonk-v02-masked/run-$JOB/`, including the exact staged launcher and overlays, prompt and checkpoint digests, image hash, Slurm and GPU receipts, and arm order and status. Deployment metadata identifies the command and its inputs. Each full cell is under `<arm>/<block>`. The client flushes completed request records as they arrive for interrupted runs, and saves a canonical request file in prompt-major order on completion. The measured wall interval excludes the counter flush. The smoke fixed cells are under `<arm>/fixed/timing-r<repeat>-n<load>`, and forced admission is under `<arm>/window`.

Archive every explicit terminal job from Clariden with the staged CPU launcher, including failed allocations with partial results. The launcher places the archive and digests in the private project store.

```bash
src=/iopsstor/scratch/cscs/$USER/chonk-v02-masked/source/$SERVING_SHA/experiments/chonk-rollout
CHONK_ARCHIVE_CAMPAIGN=chonk-v02-long-drafts-20261129 \
    sbatch --export=ALL "$src/archive_live.sbatch" "$src" "$JOB:raw-only"
```
