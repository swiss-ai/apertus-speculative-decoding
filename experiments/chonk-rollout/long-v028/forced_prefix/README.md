# Chonk full-model forced-prefix score check

This untimed diagnostic complements the trained-layer checks and the natural serial greedy diagnostic in the long-draft protocol. It uses the pinned vLLM 0.28.0 image and Chonk checkpoint from the longer-draft experiment, with the same DSpark drafter and matched KDA serving overlays. It runs one synthetic prompt on DP rank 0 for compact k=3 and both backends at k=5 and k=7. The additional worker and scheduler classes are enabled only for this allocation. The allocation uses synchronous scheduling so the diagnostic can shorten specific offers before the scheduler builds the batch.

The worker retains the first *p* actual proposals and supplies a fixed replacement or bonus token. The regular runner receives the resulting acceptance and rejection lengths and commits state normally. It saves the full-vocabulary LM-head scores at the verify row for the accepted prefix and at the first forward after commit, with the replacement or bonus token as the input. At both score points the reducer checks the exact token history. The full-width cases cover every *p* from zero through *k*. A second fixture includes two shortened offers alongside a full-width offer in the same batch with mixed acceptance. It reaches the response cap at the post-commit observation for the two rows that accept one draft. The diagnostic also runs the trained-layer state and convolution checks at k=3 with both full-width and ragged queries.

The plain target performs two sequential one-token replays of each exact history on rank 0. The reducer requires both comparisons against plain and the comparison between the plain repeats to meet a maximum absolute difference of 0.50 logits and an RMS difference of 0.10 across the vocabulary. These are diagnostic tolerances for BF16 and FP8 serving. It records mean and centered differences, top-two score margins and argmax agreement. For compact k=5 and k=7 it also reports the comparison with snapshots wherever the real proposals produce identical histories. The existing unforced greedy diagnostic and mask canary cover their original request settings.

## Run on Clariden

Use a committed checkout on Clariden and the ID of a completed longer-draft serial block whose protected scratch directory is available. The submission below takes its base image, checkpoint receipts and validated overlays from that block. It writes a fresh allocation directory and records the diagnostic and serving revisions, allocation, model and image digests, commands and observations.

```bash
repo=$(git rev-parse --show-toplevel)
tool=$repo/experiments/chonk-rollout/long-v028/forced_prefix
sbatch "$tool/run.sbatch" "$repo" 4067370
```

The private run directory is `/iopsstor/scratch/cscs/$USER/chonk-v02-masked/run-$JOB/`. Check `prefix-score-report.json` and `complete-time.txt`. A failed tolerance still produces the report with per-case numbers. Archive the full allocation and its accounting, including the input histories, FP32 vocabulary score rows and backend receipts. The CPU checks for the dataset and comparator use NumPy.

```bash
python3 -m unittest discover -s "$tool" -p 'test_*.py'
```
