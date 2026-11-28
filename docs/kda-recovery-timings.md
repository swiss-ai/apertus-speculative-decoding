# KDA verification and recovery at fixed admitted load

On GH200, full snapshots usually finished the recurrent part of a verification step faster. Compact recovery won when a long draft was rejected early at high occupancy. With Chonk dimensions, k=7 and zero accepted drafts, compact verification plus commit took 7.88 ms at batch 53, against 8.36 ms for snapshots on the second node. At batch 1 the same comparison was 0.606 vs 0.273 ms. With k=3 and one accepted draft at batch 53, compact verification itself was faster (3.65 vs 4.56 ms), but the combined compact path took 5.43 ms. The accepted prefix affects the cost of recovery after sampling.

![Cost of compact state relative to snapshots for two target geometries](../results/chonk/kernel-study/report-20261128/recovery-cost.png)

Across both runs, snapshots won 46 of 48 distinct Chonk configurations. Compact won at k=7 with zero accepted drafts at batch 32 and 53 on both nodes. The largest between-node change in the compact/snapshot time ratio was 2.4% relative. The Kimi-K3 TP8 layer geometry showed a compact win in one of 48 configurations on both runs. Each figure cell uses the median within a job, then the median of the two job ratios. [Per-run phase timings and counter windows](../results/chonk/kernel-study/report-20261128/timings.json)

## Measurement scope

- Stock vLLM Kimi-K3 NVIDIA operators from the Clariden v0.30.0 image. The compact source digest matches the merged RecoverSSM implementation. One geometry uses Chonk's 31 KDA layers and 28 heads per TP1 rank. The other uses 69 layers and 12 local heads per Kimi-K3 TP8 rank. Both use 128-dimensional heads, BF16 activations, FP32 recurrent state, a bounded gate and three convolution history positions. [Upstream implementation and full-model profile](https://github.com/vllm-project/vllm/pull/51855)
- Identical seeded synthetic inputs and admitted batch size for each arm. Each verification window has one mandatory input plus k proposed tokens. Snapshot verification writes all positions and the next step can select the accepted slot by index. Compact verification records the corrections, keys and gates. Its grouped commit includes convolution history compaction. The reported combined time measures both in one CUDA graph. Forward convolution, output projection, attention KV, experts, drafting, sampling, communication, admission and allocation are outside the timed interval. Cache pages are independent contiguous tensors here.
- Zero, partial and full refer to **drafts** accepted. The mandatory input commits in all three cases. Every cell compared every layer's verify output, selected recurrent state and convolution history from the same initialized state. Convolution histories matched exactly. The largest observed elementwise state difference was 3.58e-7. These checks cover the operator boundary. An integrated Chonk run must still check next-token logits after each prefix, plain/plain and spec/spec greedy controls, and sampled behavior under the production output mask at T=1.
- Seven rotated timing rounds per cell, twelve graph executions per timing. The independent second job rotated draft lengths across GPUs on a different node. The profiler sampled physical GPU counters in separate 3.5 s windows at partial acceptance. At k=3, batch 53, snapshot/compact read bandwidth was 17% / 29% of peak, write bandwidth 65% / 15% and tensor activity about 1% for both. These are device bandwidth rates during the isolated loops. Sixty of 64 counter windows contained complete sampled seconds. The other four have empty counter maps. [Raw Nsight samples](../results/chonk/kernel-study/job-4059402/run-4059402/gpu-metrics/per-second.csv.gz)

## Reproduction

The benchmark uses only generated tensors. No model checkpoint or corpus is loaded. Launch from an isolated checkout on Clariden. The frozen run directories contain the executed scripts, Git branch/commit, container path and digest, GPU inventory, Slurm record, source hashes, stdout and per-cell samples. Job 4059369 failed on a Python module-name collision before producing any measurement. Jobs 4059385 and 4059402 completed 96 cells each. The three allocations used 0.32 GPU-hours including the failed launch (4 × 290 s). [Raw runs](../results/chonk/kernel-study)

```bash
KDA_BRANCH=$(git branch --show-current) KDA_REVISION=$(git rev-parse HEAD) \
  sbatch --output=launch-%j.out experiments/kda-recovery/run.sh
# To reproduce the counter run, also export KDA_PROFILE=1, KDA_ROTATE=1 and NSYS.
PYTHONPATH=src python experiments/kda-recovery/report.py NEW_REPORT_DIR \
  results/chonk/kernel-study/job-4059385/run-4059385 \
  results/chonk/kernel-study/job-4059402/run-4059402
```
