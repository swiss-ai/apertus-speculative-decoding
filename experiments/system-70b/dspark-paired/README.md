# Paired DSpark on Apertus-v1.5-70B TP4

Compare the epoch-10 thinking-off head with newly served Apertus-v1.5-70B plain on the same four-GH200 node per allocation. The pinned model, checkpoint, image and overlays match the December 1 k-grid. Every server uses the target's native chat template. A smoke allocation checks the served render against local native token IDs in each request mode and verifies a real reasoning and final completion before timing.

The campaign tests whether the existing head delivers at least 1.10× thinking-on reasoning throughput over plain. A passing decision requires a deployment-level 95% interval excluding parity, passing calibrated greedy controls, and p95 TTFT and TPOT within 10% of plain. A drop of five percentage points in GSM8K accuracy or final-answer completion triggers review. A mixed-training pilot requires a repeatable shortfall attributable to low draft acceptance. The expectation is that the head helps throughput in its training mode and that thinking-on gains may be smaller.

The screen uses two blocks with fresh plain, DSpark k=3 and DSpark k=7 deployments. The confirmation uses five independent blocks with frozen screen selections. Preserve same-node plain pairing if a block needs multiple allocations. Keep restricted prompts and raw decoded captures on Clariden. Historical December 1 jobs remain independent of this campaign.

## Clariden launch

Use a source archive on `/iopsstor` with `REVISION`, `SOURCE_BRANCH`, and `SOURCE_MANIFEST` as in the k-grid runner. For timed jobs, include `SHARED_REVISION` with the original commit for the shared client and matrix. The local source commit pins the integrated code. The archive needs `src/`, this directory, the k-grid runner, `workloads/smoke.jsonl`, and `experiments/smoke-70b/experiment.yaml`.

```bash
export PYTHONPATH=src
runner=experiments/system-70b/dspark-paired/run-paired.py
submit=experiments/system-70b/dspark-paired/submit.sh
py=~/venvs/apertus-bench/bin/python
"$py" "$runner" prepare --campaign "$SMOKE" --preflight "$PREFLIGHT"
"$submit" "$SMOKE" smoke
# Once the smoke allocation passes:
"$py" "$runner" prepare --campaign "$CAMPAIGN" --preflight "$PREFLIGHT" \
  --corpus "$FROZEN" --native-smoke "$SMOKE/smoke"
for block in 1 2; do
  "$submit" "$CAMPAIGN" screen "$block"
done
# Once both screen blocks have completed and their artifacts are verified:
"$py" -m apertus_bench.dspark_paired select --size 70b --root "$CAMPAIGN/screen" \
  --out "$CAMPAIGN/selection.json"
"$py" "$runner" project --campaign "$CAMPAIGN" --selection "$CAMPAIGN/selection.json" \
  --output "$CAMPAIGN/confirmation-projection.json"
# Set PARTS to recommended_partitions, which includes the independent plain restart.
for block in 1 2 3 4 5; do
  for part in $(seq 1 "$PARTS"); do
    "$submit" "$CAMPAIGN" confirm "$block" "$part" "$PARTS" "$CAMPAIGN/selection.json"
  done
done
```

Each allocation starts the independent plain control and then the measured engines in the matrix order. Each deployment runs native mode validation and captures both modes twice on the project smoke set before timed cells. The correctness comparison applies the protocol margins to both capture pairs against independent plain and within-deployment controls. The raw captures, per-pair calibration reports and aggregate gates are under the corresponding block and partition. Each part has an independent plain timing arm on the same node as its corresponding DSpark arms.

After each engine stops, the runner checks that all four GPUs return near their launch-time memory usage. It can clean up leftover processes owned by that deployment before starting the next engine. It records the measured drain and any forced cleanup alongside the serving status.

The raw campaign holds corpus and reference digests, pinned runtime rechecks, exact commands, engine logs, client requests and metric snapshots, and launch and GPU logs by allocation. Record Slurm accounting including GPU time for all jobs before publishing the aggregate results.

After both stages, run the shared `report` command on `$CAMPAIGN/confirm` with the frozen selection and save `$CAMPAIGN/confirmation-report.json`. From Clariden, run `archive.py --smoke "$SMOKE" --campaign "$CAMPAIGN" --archive "$RAW_ARCHIVE" --shareable "$AGGREGATE_ARCHIVE"`, passing each source archive with `--source TAR_FILE`. Use a new raw archive directory under `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive`. The raw copy excludes JIT caches and verifies the per-allocation hashes. The shareable copy includes aggregate results and provenance. Both contain accounting for the submitted jobs and an archive checksum manifest.

Pass each failed smoke root with `--failed-smoke` to include its logs and allocated GPU-hours. The shareable archive includes the CAPSTOR receipt and the raw per-file checksum manifest for request rows and metric snapshots.

`drive.py` advances these stages on the Clariden login node. Pass the smoke root and job ID, the frozen corpus, the new campaign and archive paths, and the source archives. It checks Slurm and the run artifacts and polls once per 60 seconds by default. The default wait window is 48 hours. With `--follow`, the controller reconciles existing launches and resumes polling after a wait window ends. Rerunning it with the same configuration also reuses recorded job IDs. Submission receipts are stored beside each launch script. After a submission cap rejection, the next attempt checks the active queue and accounting for the unique launch tag or submit command before sending another request.

When a screen has been admitted to Clariden's preemptable partition with scheduler requeue disabled, use `--retry-preempted-screen` and set the submitter to use the normal partition for replacements. A Slurm-confirmed preemption moves the interrupted output and launch receipt to job-specific archive paths. The replacement runs the complete logical partition on one new allocation, including its plain engine and calibration restart. The unchanged control and data files from the interrupted attempt remain in the raw archive and its Slurm accounting.

## Matched training-data comparison

Compare one epoch of on-only training with one epoch on mixed data, then compare each with the existing ten-epoch thinking-off reference. Only the two one-epoch heads isolate the training-data mixture. Use the same 70B target, TP4 runtime, native template, prompt order, maximum tokens and seeds across arms. The primary comparison is mixed versus on-only, reported separately for thinking on and off at C=1 and C=32. The secondary comparisons place each trained head against the existing reference and fresh plain serving. Report both repeated blocks, six-slice geometric means, latency, speculative acceptance, final-answer completion, GSM8K quality and calibrated greedy gates. Preserve any failed gate next to its timing result.

Freeze the candidate identities and realized optimizer budgets from the completed training exports with `"$py" "$runner" freeze-heads "$EXPORT_ROOT/heads" "$HEAD_PINS"`. The two receipts must agree on the target, held-out conversation split, optimizer steps, supervised tokens and total consumed examples. The reducer reports each arm’s realized budget and on/off mix. Compare the two training distributions using the documented assignment and coverage of complete responses. `candidate-heads.json` maps the keys `on-only` and `mixed` to objects containing the training ledger, its receipt digest, `path` (absolute directory) and `checkpoint_sha256` (the project digest over config.json and all sorted safetensor files). Retain the two export reports and training-budget receipts with the run. Use the [screen selection](../../../results/70b/dspark-paired/campaign-20261202/screen/selection.json) for all three heads. It gives k=7 at C=1 and k=3 at C=32 for both modes. This tests the same speculative work settings across heads.

The matched stage uses the 24 held-out prompts per slice after the eight screening prompts. It runs two fresh blocks with reversed deployment order. Both rendering modes and every head for a workload/load pair always share an allocation with plain and its independent correctness restart. Use one allocation per block (`PARTS=1`). Applying the campaign’s greedy timing projection to each reference-screen cell, including 1.35× timing headroom and 1,200 seconds for each engine startup/control, gives 5.44 hours per block at reference-head speed. Using the slower of plain and reference timings for each candidate cell gives 6.63 hours per block. Both fit the 12-hour limit. Split by load and slice only if observed timings require it. There are 192 timed cells across all blocks. Before launch, verify the training and export receipts, the reference selection SHA-256 and the frozen evaluation corpus. The job rehashes both exported checkpoints before and after timing.

```bash
"$py" "$runner" prepare --campaign "$MATCHED" --preflight "$PREFLIGHT" \
  --corpus "$FROZEN" --native-smoke "$SMOKE/smoke" --candidate-heads "$HEAD_PINS"
for block in 1 2; do
  for part in $(seq 1 "$PARTS"); do
    "$submit" "$MATCHED" matched "$block" "$part" "$PARTS" "$SELECTION"
  done
done
PYTHONPATH=src "$py" experiments/system-70b/dspark-paired/report-matched.py \
  "$MATCHED" "$SELECTION" "$MATCHED/matched-report.json"
```

The reducer checks input hashes, paired deployments, correctness gate identity, counts and repeat independence. Its 288 pair records contain per-cell rates, latencies, quality and absolute speculative metrics for all six pairings of the four arms. Each summary flags whether all contributing speculative deployments passed greedy correctness. With two independent blocks, quote their observed effects and show the range. Keep request rows and decoded captures in the protected run archive.

For unattended continuation, pass `--matched-exports "$EXPORT_ROOT/heads" --reference-selection "$SELECTION"` to the existing `drive.py` controller along with the independently archived reference smoke, corpus, new campaign and archive paths. It waits for both atomically published training receipts, freezes the weights and budget evidence, reconciles two new matched allocation IDs, reduces results and archives raw artifacts. Its archive also includes the previously admitted reference smoke. Attribute that existing smoke separately from the two newly allocated blocks.
