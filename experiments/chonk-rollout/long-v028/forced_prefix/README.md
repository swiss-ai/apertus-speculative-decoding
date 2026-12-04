# Chonk full-model forced-prefix score check

This untimed diagnostic complements the trained-layer checks and the natural serial greedy diagnostic in the long-draft protocol. It uses the pinned vLLM 0.28.0 image and Chonk checkpoint from the longer-draft experiment, with the same DSpark drafter and matched KDA serving overlays. It runs one synthetic prompt on DP rank 0 for compact k=3 and both backends at k=5 and k=7. The additional worker and scheduler classes are enabled only for this allocation. The allocation uses synchronous scheduling so the diagnostic can shorten specific offers before the scheduler builds the batch.

The worker retains the first *p* actual proposals and supplies a fixed replacement or bonus token. The regular runner receives the resulting acceptance and rejection lengths and commits state normally. It saves the full-vocabulary LM-head scores at the verify row for the accepted prefix and at the first forward after commit, with the replacement or bonus token as the input. At both score points the reducer checks the exact token history. The full-width cases cover every *p* from zero through *k*. A second fixture includes two shortened offers alongside a full-width offer in the same batch with mixed acceptance. For the two rows that accept one draft, the post-commit forward verifies one proposal and emits the final token at the response cap. The diagnostic also runs the trained-layer state and convolution checks at k=3 with both full-width and ragged queries.

The plain target performs two sequential one-token replays of each exact history on rank 0. The reducer requires both comparisons against plain and the comparison between the plain repeats to meet a maximum absolute difference of 0.50 logits and an RMS difference of 0.10 across the vocabulary. These are diagnostic tolerances for BF16 and FP8 serving. It records mean and centered differences, top-two score margins and argmax agreement. For compact k=5 and k=7 it also reports the comparison with snapshots wherever the real proposals produce identical histories. The existing unforced greedy diagnostic and mask canary cover their original request settings.

## Run on Clariden

Submit from the committed local diagnostic branch. The controller stages a checksummed Git archive containing only the diagnostic and supporting sources. It uses the image, checkpoint receipts and validated overlays from completed serial block `4067370` in protected scratch. The new allocation records the diagnostic and serving revisions, source archive and per-file digests, allocation, model and image digests, commands and observations.

```bash
tool=experiments/chonk-rollout/long-v028/forced_prefix
bash "$tool/submit.sh" 4067370
# Use a two-hour normal allocation when needed.
CHONK_PREFIX_PARTITION=normal bash "$tool/submit.sh" 4067370
```

The private run directory is `/iopsstor/scratch/cscs/$USER/chonk-v02-masked/run-$JOB/`. Check `prefix-score-report.json` and `complete-time.txt`. A failed tolerance still produces the report with per-case numbers. Each allocation uses fresh compiler caches in sibling scratch storage and records their paths in the serving environment receipts. After any terminal outcome, archive the full allocation and its accounting from Clariden. In the following command, use the diagnostic commit recorded in the run's `diagnostic-commit.txt` as `DIAGNOSTIC_SHA`.

```bash
source=/iopsstor/scratch/cscs/$USER/chonk-v02-masked/diagnostic-source/$DIAGNOSTIC_SHA
archive_tool=$source/files/experiments/chonk-rollout
CHONK_ARCHIVE_CAMPAIGN=chonk-v02-long-drafts-20261129 \
    sbatch --export=ALL "$archive_tool/archive_live.sbatch" "$archive_tool" "$JOB:raw-only"
```

The CPU checks for the dataset and comparator use NumPy.

```bash
python3 -m unittest discover -s "$tool" -p 'test_*.py'
```
