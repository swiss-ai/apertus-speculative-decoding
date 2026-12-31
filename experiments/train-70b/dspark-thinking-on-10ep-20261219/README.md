# Apertus 1.5 70B DSpark thinking-on · ten-epoch plan

**December 31, 2026 · first new checkpoint at 22,081.** [Job 833308 on Beverin](../../../results/70b/dspark/thinking-on-10ep-20261222/README.md#first-checkpoint-back-on-beverin) resumed the [independently verified checkpoint](../../../results/70b/dspark/thinking-on-10ep-20261222/4346809/finish/manifest.sha256) from step 21,993. All 53 repeated updates matched the prior input records on all 32 ranks. This save includes 35 further updates, leaving 433 to the second validation at 22,514. The earlier setup and allocation plans are retained below.

The separate one-epoch baseline reached step 11,257 after [job 814888](https://github.com/swiss-ai/apertus-speculative-decoding/tree/c77ee27415203b4c97875b9cac7602fd1f6cfbe1/results/70b/dspark/thinking-data-20261204/recovery/814888) resumed at step 6,840 and completed the final 4,417 updates. Its [checkpoint scan](https://github.com/swiss-ai/apertus-speculative-decoding/blob/c77ee27415203b4c97875b9cac7602fd1f6cfbe1/results/70b/dspark/thinking-data-20261204/recovery/816012/finiteness-scan.json) confirms both learning rates reached zero. [Job 816014](https://github.com/swiss-ai/apertus-speculative-decoding/blob/87f8d2746251485cfcf27a16ffdadfec3b387b1c/results/70b/dspark/thinking-data-20261204/recovery/816014/allocation-summary.json) validated that checkpoint with zero additional updates. The [held-out baseline](https://github.com/swiss-ai/apertus-speculative-decoding/blob/87f8d2746251485cfcf27a16ffdadfec3b387b1c/results/70b/dspark/thinking-data-20261204/recovery/816014/val_metrics.json) is 0.442423 loss and 4.1564 greedy accepted tokens per block including the verifier’s bonus token. The first epoch of the ten-epoch schedule has a different pack order and ends with a learning rate of 0.000272726.

The question is whether ten passes over the thinking-on corpus improve held-out drafting and paired serving performance. Keep the one-epoch head as an external baseline. Within this run, compare the saved heads from epochs 1, 5 and 10 to measure progress under the same schedule. The separate one-epoch run used a different peak learning rate and decay horizon.

## Return to Beverin from the scanned copy

[Request 833330](../../../results/70b/dspark/thinking-on-10ep-20261222/README.md#beverin-continuation-after-833308) depends on a clean exit from 833308. It uses the same verified recovery tree and targets 31,355 in epoch three. Resolve the next update from the actual checked checkpoint. A later job that crosses 33,771 needs the hash of the completed second validation.

On December 31, 2026, [Beverin job 833308](../../../results/70b/dspark/thinking-on-10ep-20261222/README.md#beverin-restart-at-step-21993) started at 11:46:28 UTC. The [queue probes](../../../results/70b/dspark/thinking-on-10ep-20261222/queue-20261231.csv) used `sbatch --test-only` with account `infra01`, exclusive nodes, one task per node, no requeue and a trivial command. Smaller MI300A requests showed no scheduling advantage. MI200 had a later estimate and lacks the memory for the same two-GPU target placement. The running allocation retained the 16-node configuration.

Can the MI300A trainer resume the independently scanned step 21,993, validate epoch two, and rejoin the [remaining budget](remaining_budget.tsv) at 25,400? The two earlier requests [closed without training](../../../results/70b/dspark/thinking-on-10ep-20261222/README.md#two-requests-closed-without-a-training-update). Preserve the original Beverin tree at 21,460 and the preempted allocation’s logs through 22,046.

Use the same 16 nodes, 32 ranks, two target GPUs per node, frozen packs and 112,570-update schedule. The [launcher](../../../methods/dspark/train/thinking-on/launch-ten.sh) checks the quota, queue and recorded exit of 828188. The [handoff check](beverin_return.py) requires proof that 4346887 never received nodes. It verifies the shared recovery manifest and runs the same checkpoint checks as the [Clariden recovery](clariden_resume.py). The compute node verifies all five files, the 224 retained rank logs and the first validation, then saves an independent copy of the input before training. Keep the checkpoint ring and allow one attempt with automatic rollback disabled. The closing scan checks that no retained update repeated and that the new validation belongs to this job. A linked successor rechecks both validations before training.

From step 21,993, allow 3,407 updates at 13.4 seconds each, 7 h 30 min for one full validation, an hour for startup, 40 minutes for shutdown and ten minutes of margin. This comes to 22 h 1 min. Request 22 h 15 min, up to 1,424 GPU-hours. Keep the 25,400 boundary so the next job can use the existing 31,355 target.

Run the following check in the deployed revision. Use `start-return` with the same arguments for one submission when it passes. Continue to use the `-return` modes for subsequent allocations in this recovery tree. Their ordinary successful predecessors must pass the original audit and scan checks.

```bash
bash "$scripts/launch-ten.sh" check-return 4346115 21993 25400 \
  5694c3058856c3e4a751622b31d51417b164f520ea50a2fc6ad2d7b52f85772a
```

Verify the scheduled input on every rank for updates 21,994 through 22,046 and the first new update at 22,047. Expect pack 312319 on rank one at 22,047. Require a complete validation on all 274,948 held-out rows at 22,514 before any epoch-three updates. Stop on any mismatch, repeated retained input, thinking-off content, failed validation or nonfinite state. Only an audited exit with matching consumption and checkpoint hashes qualifies for continuation.

## Clariden restore check at step 21,460

Can the pinned trainer restore the Beverin checkpoint on Clariden while the Capstor scratch quota blocks new Beverin allocations? The [debug job](clariden-restore.sbatch) uses four diagnostic ranks on one node. The production run, model, code and frozen data mount read-only. The job records its own image, source, dependencies and logs. Synthetic training uses temporary files only.

Expect matching hashes for all five checkpoint files, finite weights and optimizer state, all ten pack orders, the same 32 packs for step 21,461 and the 120-update synthetic resume test. Require the [restore check](clariden_restore.py) to recover epoch two at local step 10,203, both rates on the original schedule and exact trainable weights on four CUDA ranks. No production update, server launch or change to job 828188 is part of this test. Failure blocks a platform switch. Success qualifies only a separate isolated 16-node test of the original 32 training ranks, target extraction, pack replay, update and save.

## Distributed Clariden test from step 21,460

[Job 4342882](../../../results/70b/dspark/thinking-on-10ep-20261222/README.md#clariden-restored-the-checkpoint-on-four-gpus) passed the read-only restore. Can Clariden also extract features and perform the next 64 updates on the same schedule? The [test](../../../results/70b/dspark/thinking-on-10ep-20261222/4344824/launch.sbatch) uses 16 exclusive GH200 nodes, with two GPUs per node for tensor-parallel target extraction and two for training. It requests up to 2 h 30 min on the preemptable partition (160 GPU-hours maximum), with one attempt and a 40-minute shutdown allowance. Interruption leaves the Beverin checkpoint available.

The [copy step](clariden_stage.py) verifies the checkpoint, epoch-one validation and all 160 earlier rank logs. It creates independent files under `clariden-trial-21460-<revision>/training` in this study. The 16 workers mount the original run, data, model and sources read-only. Keep the trainer patch, 32 ranks, frozen pack order, optimizer states and 112,570-update schedule. The target and trainer move from ROCm to CUDA. Use the pinned Swiss AI image with the [feature extraction patch](../../../serving/patches/vllm-apertus-eagle3-aux-layers.patch) and the wheels recorded by the restore job. No other experiment changes.

Expect the full 8,192-token replay to pass before the first update. Require the correct target hashes on all 16 nodes, exact pack receipts for updates 21,461–21,524, matching scheduler rates, finite gradients and losses, a fresh checkpoint scan, 688,768 cumulative rank updates and no replays, rollbacks or thinking-off samples. Check that the original checkpoint is unchanged. Compare the replay and loss and gradient trends against Beverin before extending this copy. Its last 64 logged updates averaged 0.35980 loss and 0.16315 gradient norm. Hardware may affect rounding. Investigate any unexplained shift and keep the original as the recovery point if checks fail. The second validation remains due at 22,514.

## Continue from the verified save at 21,993

Use the [checked copy](../../../results/70b/dspark/thinking-on-10ep-20261222/4346809/finish/recovery.json) created by job 4346809. Preserve job 4346115 as preempted. The first continuation after the interruption must cross step 22,514 and validate epoch two before it records any epoch-three update. The [resume checks](clariden_resume.py) compare the failed audit, recovery manifest, separate scan ID, saved state and rate, and verify the 224 retained rank logs and epoch-one weights on the allocated node. The [script](clariden-resume.sbatch) backs up the complete input before training. Only this interrupted predecessor can use that route. Further ordinary continuations require a clean exit and the usual full scan.

Use 16 nodes with the same 32 ranks and frozen packs. The first 53 updates must reproduce the scheduled inputs through 22,046 once. Verify the next pack on rank one is 312319 at 22,047. Then check the full validation at 22,514, the unchanged first validation, the exit scan and the cumulative receipts. Stop on a missing or duplicate update, thinking-off content or invalid checkpoint. Keep the one-epoch baseline and the original files at 21,460 and 21,993 separate.

On December 30 around 06:08 UTC, Slurm forecast 12:30 UTC for a 24-hour preemptable request and 23:26 UTC for both 11 and 12 hours on normal. Normal had all 350 group nodes in use. A combined request was ineligible. Recheck before submission. The earlier slot comes with eviction risk, including a full validation restart if interrupted. The last 468 intervals between the first and last committed updates averaged 6.11 s including saves. At 7 s per update, allow 60 minutes for startup, 7 h 30 min for validation, 40 minutes for shutdown and 10 minutes of margin. Aim for step 29,535 on preemptable (7,542 updates, at most 1,536 GPU-hours). Use step 23,364 on normal if that is the better window (1,371 updates, at most 768 GPU-hours).

Use the deployed campaign directory for the check. After it passes, change `check` to `start` for a single submission. For the 12-hour alternative, replace the stop and use `normal 12`.

```bash
bash "$campaign/clariden-submit.sh" check 4346115 21993 29535 \
  5694c3058856c3e4a751622b31d51417b164f520ea50a2fc6ad2d7b52f85772a \
  b2309826428a4aa7980e22e43610c4f5f63a2b7b391c59416682528ce5aa6b97 \
  preemptable 24
```

## Recover the preempted Clariden allocation

[Job 4346115](../../../results/70b/dspark/thinking-on-10ep-20261222/README.md#clariden-preemption-after-the-save-at-step-21993) saved step 21,993 before Slurm stopped the allocation. Can this checkpoint resume the same schedule at 21,994 after the interruption? First use the [one-node check](clariden-recover.sbatch) on the debug partition (up to 20 minutes or 1.33 GPU-hours) with the same image, frozen packs and [recovery checks](clariden_recover.py). Start no optimizer or extraction server. Mount the interrupted training area read-only.

Verify all 522 completed updates against the frozen input and all earlier receipts. Preserve all 53 unsaved updates in the original logs and record them separately from retained progress. Create a new copy containing only the committed history through step 21,993. Require all 703,776 retained rank updates, no duplicates or thinking-off samples, unchanged epoch-one validation, matching learning rates, independent file hashes and a fresh scan of the model and optimizer. A failed check blocks continuation from that copy. After a successful scan and audit, resume from the verified copy, replaying the lost work once. The original interrupted job stays recorded as preempted.

## Continue the verified Clariden copy

Can the same 32 ranks reach and validate the end of epoch two on Clariden and then continue the original schedule? Keep all ten frozen pack orders, the target, trainer patch, optimizer, fp32 reductions and the two extraction and two training GPUs on each of 16 nodes. The [launcher](clariden-resume.sbatch) uses the same CUDA image, model configuration, overlay and wheels as the [isolated test](../../../results/70b/dspark/thinking-on-10ep-20261222/4344824/launch.sbatch). Keep the restored run under `clariden-trial-21460-783798d12032a40bfc1a10a9e09fd02871b520a6/training`. Each request and each Slurm deployment has its own directory.

The first window targets 29,066, including the complete validation at step 22,514. At 03:55 UTC on December 30, Slurm estimated a 07:57 start for 24 hours on preemptable and 20:10 for 12 hours on normal. The normal partition was at its 350-node group limit. Choose the earlier preemptable window subject to rechecking the queue. Allow up to 1,536 GPU-hours for that allocation. Budget 7 s per update against the short test's 6.54 s average, 60 min for setup, 7 h 30 min for validation against 6 h 22 min on Beverin, 40 min for shutdown and 10 min of margin. The 12-hour fallback targets 22,895 (768 GPU-hours). These are estimates. Recompute the stop from measured progress and current queue conditions after each allocation.

Use a clean copy of the committed payload on Clariden. Set `campaign` to this directory inside that copy. The [submission script](clariden-submit.sh) accepts the previous job, verified step, target stop, scan hash, finish manifest hash, partition and hours. For this first window, check the following arguments before changing `check` to `start` once.

```bash
bash "$campaign/clariden-submit.sh" check 4344824 21524 29066 \
  5a7ba49d4c0dae5bb2fc5ca7cdcbd9694bbd58eb846938c76996e6282971c436 \
  bc19138bc54824e5ac8d57e210c780424b55e0e3637b073e9a02fbc12e8bede0 \
  preemptable 24
```

Verify the prior deployment, scan, original validation records and weight hashes with the [resume checks](clariden_resume.py). Copy and rehash all six input checkpoint files under `resume-checkpoint` before rotation. Require the target replay and exact next packs and rates before accepting new progress. After the allocation, require a successful audit, finite checkpoint, exact cumulative receipts, no replay, rollback or thinking-off data, and all completed validation hashes in `validated-epochs.json`. Require both the new epoch checkpoint and its validation record to name the current Slurm job. Compare the new held-out metrics with epoch one and the separate one-epoch head. Retain the planned full ten epochs. Recheck the actual checkpoint even if the job ends early. Use a stop of zero only for the final window ending at 112,570.

Only one request can claim a given predecessor across code revisions. No automatic requeue. On interruption or uncertain submission, inspect the reservation, scheduler response, queue, accounting and latest verified checkpoint before taking any recovery action. Preserve the existing request, logs and reservation with the recovery record. A partial allocation needs its own scan and reconciliation before further training. Never start a second writer on this copy.

## Match the 8B learning-rate schedule

The [8B thinking-on command](https://github.com/swiss-ai/apertus-speculative-decoding/blob/d3c12adb3a5fee5cd3f54a2d6d8ba775d46c47a2/release/dspark/8b-on/train_command.txt) and [configuration](https://github.com/swiss-ai/apertus-speculative-decoding/blob/d3c12adb3a5fee5cd3f54a2d6d8ba775d46c47a2/release/dspark/8b-on/run.yaml) specify ten epochs and a peak rate of 0.0003. The released [training state](https://github.com/swiss-ai/apertus-speculative-decoding/blob/d3c12adb3a5fee5cd3f54a2d6d8ba775d46c47a2/release/dspark/8b-on/training_state.json) records epoch index 9 and step 587,541. The command leaves the scheduler at its default. The pinned Speculators [schema](https://github.com/vllm-project/speculators/blob/7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00/src/speculators/train/config/schema.py#L372-L388) and [trainer](https://github.com/vllm-project/speculators/blob/7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00/src/speculators/train/trainer.py#L159-L198) select linear decay and integer 1% warmup across the entire run. The [8B patch](https://github.com/swiss-ai/apertus-speculative-decoding/blob/d3c12adb3a5fee5cd3f54a2d6d8ba775d46c47a2/release/dspark/8b-on/speculators.patch) leaves those defaults intact.

| Setting | Released 8B thinking-on | Proposed 70B thinking-on |
|---|---:|---:|
| Epochs | 10 | 10 |
| Peak learning rate | 0.0003 | 0.0003 |
| Warmup and decay | 1% then linear to zero | 1,125 updates then linear to zero |
| Training ranks | 4 | 32 |
| Positions per rank | 16,384 | 8,192 |
| Maximum anchors per rank | 1,024 | 512 |
| Positions per update | 65,536 | 262,144 |
| Maximum anchors per update | 4,096 | 16,384 |
| Total updates | 587,541 observed | 112,570 planned |

Retain the 16-node Beverin layout and use the 8B peak rate directly. The larger global batch makes this a change from the [previous 70B ten-epoch thinking-off recipe](https://github.com/swiss-ai/apertus-speculative-decoding/blob/57091f5ba791245aa11286e1f375db9ab776dd3e/release/dspark/70b-off/run-provenance/train_command.txt), which scaled the peak to 0.0006. Check early learning and gradient norms in the pilot. Keep the learning-rate horizon fixed through every allocation and resume.

| Completed updates | Milestone | Rate for the next update |
|---:|---|---:|
| 0 | Fresh initialization | 0 |
| 1,125 | End of warmup | 0.000300000 |
| 11,257 | Epoch 1 | 0.000272726 |
| 56,285 | Epoch 5 | 0.000151514 |
| 101,313 | Epoch 9 | 0.000030303 |
| 112,570 | Epoch 10 | 0 |

The [one-epoch baseline](../../../results/70b/dspark/thinking-data-20261204/recovery/808630/run.yaml) warms up over 112 updates and exhausts its learning rate at step 11,257. Its saved [step-6,840 rate](../../../results/70b/dspark/thinking-data-20261204/recovery/808630/finiteness-scan.json) is 0.000237793. The proposed schedule would have reached 0.000284616 at that point. Starting fresh preserves the intended trajectory and avoids a jump after the first epoch.

## Data, model and checks before launch

- Reuse only the thinking-on arm from [assembly 4148251](../../../results/70b/dspark/thinking-data-20261204/recovery/4148251-comparison.json). Each epoch covers 1,378,150 examples and 2,100,317,673 supervised tokens. Keep all 274,948 validation rows separate. Verify the dataset manifest, held-out split, teacher revision and pack hashes against [schedule.json](schedule.json).
- Use 16 MI300A nodes, two TP2 extraction GPUs and two FSDP training ranks per node. Retain 8,193 extraction positions for 8,192 input tokens and the extra decode token. Keep the five-layer head, target layers 1/20/39/58/77, block size 8, Markov rank 256, confidence head, eager loss with CE 0.1 and TV 0.9, Muon and AdamW, and seed 42. Preserve the [recorded environment](../../../results/70b/dspark/thinking-data-20261204/recovery/808630/environment.toml) and [trainer patch](../../../results/70b/dspark/thinking-data-20261204/recovery/808630/speculators.patch).
- The [ten-epoch launcher](../../../methods/dspark/train/thinking-on/launch-ten.sh) keeps its own run ID and storage. The [sampler](../../../methods/dspark/train/thinking-on/pack_runtime.py) checks the pack order and global step against the schedule. The [checkpoint ring](../../../methods/dspark/beverin/multi_epoch.py) holds the current state and [per-epoch evidence](../../../methods/dspark/train/thinking-on/epoch_results.py) binds each held-out result to its model. The [original campaign](../../../methods/dspark/train/thinking-on/campaign.sh) retains its one-epoch settings and pinned source.
- Shuffle whole frozen packs deterministically each epoch. For zero-based epoch `e`, apply PCG64 with seed `0 + e` to the 360,224 base pack IDs and reshape to 11,257 updates by 32 ranks. Hash the row-major little-endian uint32 array. Use the same pack ID for loading, batch verification, anchor accounting and audit. Retain the global step in each receipt. For one-based update `u`, use `divmod(u - 1, 11257)` for the epoch and local row. Replay only the unfinished suffix after a resume.
- The [synthetic test](../../../methods/dspark/train/thinking-on/smoke_epochs.py) passed locally with the pinned trainer source. It resumed at updates 5, 12, 17 and 120, including two interrupted validations. All 120 optimizer receipts and ten completed validations matched. [Beverin admission](../../../methods/dspark/train/thinking-on/ten_preflight.py) repeats this test in the actual training environment before torchrun.
- Before production, independently replay the [previously failing 8,192-token pack](../../../results/70b/dspark/thinking-data-20261204/recovery/808630/recovery-progress.json) with the new runtime. Require the original fingerprint, exact token IDs and finite hidden states. The proposed permutation places base pack 17,729 at update 9,304 on rank 27, about 33 training hours in. Check that receipt again when training reaches it.
- For the first full-layout pilot, start fresh and use the [segment stop](../../../methods/dspark/beverin/train_hooks.py) at update 640 (about 2.3 training hours). Keep the full 112,570-update schedule. Verify the finite checkpoint and all 20,480 rank receipts, then check that the first resume loads step 640, uses the saved rate and completes update 641 on all ranks. Keep checkpoint frequency 1/128 epoch, the existing numerical and rollback guards, the 40-minute shutdown margin, independent scans at allocation end and per-epoch archives.

## Completion and cost

Require 3,602,240 unique global-step/rank pairs, matching pack fingerprints, 13,781,500 example presentations, 21,003,176,730 supervised-token presentations and zero thinking-off examples. Count repeated receipts once and reject inconsistent replays. Require ten finite held-out evaluations, the final state at epoch index 9 with local step 0 and global step 112,570, an independent final scan and a verified source-to-export weight mapping.

Evaluate epochs 1, 5 and 10 on the same held-out requests, target revision, draft lengths and loads. Measure correctness, acceptance, latency and throughput against the same target-only control. A lower training loss alone cannot justify deployment. Keep the current head unless correctness passes and paired serving shows an improvement at the intended operating point. Record regressions and uncertainty.

At [12.895 seconds per update](../../../results/70b/dspark/thinking-data-20261204/recovery/808630/allocation-receipts.json), training alone projects to **403.2 hours** or **25,806 allocated GPU-hours** across 64 GPUs. The last 4,417 updates in [814888](https://github.com/swiss-ai/apertus-speculative-decoding/blob/a0d2b486526f78cd17c030a999ec11242260b070/results/70b/dspark/thinking-data-20261204/recovery/814888/epoch-receipts.json) averaged 12.563 seconds, including periodic saves. The 19-allocation lower bound at the earlier pace excludes the time for ten validation passes.

### Allocation budget with validation

The [illustrative budget](allocation_budget.tsv) fits **23 allocations including the pilot**, about **520 hours** or **33,270 MI300A GPU-hours**. This assumes 13 seconds per update, 7 h 30 min per complete validation, and one hour of startup plus a 40-minute shutdown and scan allowance per allocation. Job 814888 took [51 minutes to reach the first new update](https://github.com/swiss-ai/apertus-speculative-decoding/blob/a0d2b486526f78cd17c030a999ec11242260b070/results/70b/dspark/thinking-data-20261204/recovery/814888/startup.json). The validation allowance is a planning assumption. Queue waits, admission checks, failed attempts, export and serving are extra. A six-hour pilot and 22 full 24-hour requests would allow up to 34,176 allocated GPU-hours. The first request covers the pilot only.

[Job 816014](https://github.com/swiss-ai/apertus-speculative-decoding/blob/87f8d2746251485cfcf27a16ffdadfec3b387b1c/results/70b/dspark/thinking-data-20261204/recovery/816014/allocation-summary.json) measured **6 h 25 min 2 s** for one complete validation. The budget keeps about 65 minutes of headroom per pass because this is a single observation. If all ten passes took exactly that long, using `project(plan, update_seconds=13, validation_seconds=23102)` in [the calculator](allocation_budget.py) would still require 23 allocations and project about 509 hours (32,580 GPU-hours) including the same startup and shutdown allowances.

| Phase | Updates | Validation | Budget including margins |
|---|---|---|---:|
| Pilot | 1–640 | None | 3 h 59 min |
| Allocation 2 | 641–6,824 | None | 24 h |
| Allocation 3 | 6,825–11,176 | None | 17 h 23 min |
| Allocation 4 | 11,177–15,283 | Epoch 1 after update 11,257 | 24 h |
| Final allocation | 108,626–112,570 | Epoch 10 | 23 h 25 min |

Recalculate from the actual verified checkpoint and observed timing before each continuation. Keep the full schedule through every stop. If the last part of an epoch and its validation cannot fit, stop at or before that epoch's last regular save (local step 11,176) and validate on the next allocation. The pinned trainer checks for a segment stop before the end-of-epoch save. A segment stop on the final update of an epoch would therefore write an in-progress checkpoint. Allow the tenth epoch to finish naturally.

### Updated budget from step 21,460

[Job 826445](../../../results/70b/dspark/thinking-on-10ep-20261222/826445/finish/progress.json) averaged 13.11 seconds per update including regular saves. It saved seven steps before its target. The [remaining budget](remaining_budget.tsv) starts at that verified checkpoint and uses 13.4 seconds per update. It keeps one hour for startup, 40 minutes for shutdown and 7 h 30 min for each validation. Each full day also reserves ten minutes for an early save in the preceding job.

The remaining 91,110 updates and nine validations need **19 allocations** at these estimates. They total about 438.3 hours on 16 nodes, or 28,051 GPU-hours, before queue delays. Eighteen 24-hour jobs would leave only 1,447,200 seconds after startup and shutdown. The projected updates and validations need 1,463,874 seconds. Recheck the measured pace and queue before each submission.

| Planned allocation | Updates | Validation | Wall time |
|---|---:|---|---:|
| 6 | 21,461–25,400 | Epoch 2 after 22,514 | 24 h |
| 7 | 25,401–31,355 | None | 24 h |
| 8 | 31,356–35,295 | Epoch 3 after 33,771 | 24 h |
| 24 | 109,766–112,570 | Epoch 10 | 20 h projected |

For epochs 3–9, a linked validation job can accept an audited save up to 44 updates early. At 13.4 seconds per update, 44 updates use 589.6 seconds of the reserve. The job reads the actual step and verified scan, resumes at the next update and keeps its original stop. A larger shortfall requires a new budget. The original table has no reserve, so 828188 still requires step 21,467. The corrected epoch-two window is pinned to step 21,460. Inspect the final predecessor separately and let epoch ten finish naturally.

### Choosing the node count

For each new allocation, compare the estimated time to the same verified update, including queue time, startup, training, any full validation and the closing scan. Compare a pending job at its existing priority with fresh Slurm estimates. The [December 24 comparison](../../../results/70b/dspark/thinking-on-10ep-20261222/README.md#node-count-check) favored retaining both 16-node requests.

The [sampler](../../../methods/dspark/train/thinking-on/pack_runtime.py) and [schedule](schedule.json) require 32 ranks and 32 ordered packs per optimizer update. The [current layout](../../../methods/dspark/train/train-node.sh) places two training ranks beside a two-GPU teacher on each node. Consider fewer nodes when they shorten completion time and preserve the training recipe. Before using a denser layout, verify that it can restore both optimizers and rates, replay the full-length input, match the next 32 packs and complete a finite update and save with adequate memory. Check measured throughput and validation time against the allocation limit.

### Check a restart

Use `launch-ten.sh check PREVIOUS_JOB SAVED_STEP STOP_STEP SCAN_SHA256` on the deployed revision. For the first continuation these arguments are `818837 640 6824 3e6f6ba0e236c5d0f192a88c380455874f86667d17bfc71e63dbcd49ce580e0d`. Supply the SHA-256 of the predecessor's independent scan. Use the actual completed step even if wall time cut a segment short. Stop steps are absolute, with zero reserved for letting the final epoch and its validation finish naturally.

After the check, the same arguments with `start` request one 24-hour allocation. The launcher checks the queue, locks the campaign and reserves a separate submission directory under `after-PREVIOUS_JOB`. It checks the previous audit, active checkpoint, receipt counts and saved learning rates. The batch node checks all five checkpoint digests before starting extraction. At the end, the independent scan and cumulative receipt audit cover the new checkpoint.

For a segment wholly within an epoch, `check after-ok PREVIOUS_JOB SCRIPT_SHA256` and the matching `start` can reserve a single successor in Slurm. Use the SHA-256 of the predecessor script retrieved from Slurm. The [dependency check](../../../methods/dspark/train/thinking-on/ten_dependency.py) verifies the script and rounds the next row's budget up to whole hours. Only a successful predecessor can release the job. Before training, the batch node matches the actual deployment, receipt and scan to the predecessor, then applies the same resume checks to its actual saved step. If the previous allocation saved early, the next job starts at the first missing update. Each job retains the 40-minute shutdown margin. Review the measured timing before reserving a window with validation.

The [first ten-epoch validation](../../../results/70b/dspark/thinking-on-10ep-20261222/826444/epoch-1/validation/progress.json) took 6 h 21 min 37 s. [Job 826444](../../../results/70b/dspark/thinking-on-10ep-20261222/826444/finish/progress.json) averaged 12.66 seconds between updates outside the validation interval. Both observations fit the budget of 13 seconds per update and 7 h 30 min per validation. With the startup and shutdown allowances, a window of 4,107 updates and one validation fits in 24 hours.

After reviewing the latest checkpoint, pace and validation duration, a single successor that includes validation of epochs 2 through 9 can use `check after-ok PREVIOUS_JOB SCRIPT_SHA256 LAST_VALIDATION_SHA256`. Supply the digest of the preceding completed epoch’s `validation.json`. For the window after step 21,467 this is the [epoch-one record](../../../results/70b/dspark/thinking-on-10ep-20261222/826444/epoch-1/validation/validation.json). The launcher checks the archive, training state and metrics. The same arguments with `start` request the scheduled 24 hours. Before training, the batch node also hashes the archived weights. The [original allocation table](allocation_budget.tsv) requires a successful predecessor at its exact planned stop. The [revised windows](remaining_budget.tsv) allow the stated reserve only for epochs 3–9. If that check fails, inspect the actual checkpoint and recalculate the window. Use the ordinary restart after inspecting the final predecessor for epoch ten.

The [projected allocations](allocation_budget.tsv) include the global step before startup, the zero-based epoch index, the number of local updates to skip in that epoch and the learning rate for the first new update. Check both optimizers against that rate after restoring the scheduler. Compute it from the full training horizon before slicing the sampler. The first row starts fresh. All later rows assume the preceding allocation saved its planned last update.

For example, allocation 4 crosses the first validation boundary and ends at step 15,283. Allocation 5 should start in epoch index 1, skip 4,026 local updates and take update 15,284 at 0.000261888. If the saved step differs, recalculate the remaining budget from that step. An epoch-end checkpoint with `local_step=0` also requires checking the archived validation before starting the next epoch.

Keep each epoch's weights and validation together in `checkpoints/epochs/epoch-N/`. The [checkpoint code](../../../methods/dspark/beverin/multi_epoch.py) points `checkpoint_best` at the rotating directory `0`. A later save can replace its contents. Use the archived metrics and hashes to identify an epoch for evaluation.

### Recover a refused validation window

A clean early save can leave the queued validation job with a shorter window than the one reviewed. If that job rejects the predecessor during its initial checks, inspect both jobs before retrying. Preserve the original submission, Slurm output and checkpoint audit.

After a validation job fails before creating a deployment, use `launch-ten.sh check PREVIOUS_JOB SAVED_STEP REVISED_STOP SCAN_SHA256 REFUSED_JOB`. The job that wrote the checkpoint must have completed successfully. This form checks that no allocation for this run is active. It verifies the original submission, the reason for refusal, the preceding validation and the same predecessor evidence used by the scheduled job. The batch node rechecks the archived weights and all five checkpoint files.

If the sole pending job is the validation window that requires the missed stop, append the SHA-256 of its Slurm batch script after `REFUSED_JOB`. This form checks the live script against the submission and verifies the early checkpoint before requesting one job with [Slurm `afterany`](https://slurm.schedmd.com/sbatch.html#OPT_dependency). The original job stays in place. The replacement cannot run until that job ends.

Before training, the batch node repeats the audit and requires the original job to have created no deployment. Its log must show the expected refusal. If the job was cancelled before it received any nodes and has no log, the batch node requires a matching Slurm cancellation record with zero nodes and zero elapsed time. The launcher never cancels a job. A different failure, changed checkpoint or mismatched job stops the replacement before training.

The [December 29 quota rejection](../../../results/70b/dspark/thinking-on-10ep-20261222/rejected-20261229T192034Z/sbatch-result.json) left no job ID. After the personal Capstor scratch file count drops below quota, use `check-quota` with the [same arguments](../../../results/70b/dspark/thinking-on-10ep-20261222/rejected-20261229T192034Z/submit.cmd). Keep the script digest for a pending job or a cancellation before allocation. Omit it after a verified preflight failure. The launcher checks the original receipts, the live quota and the job history since 826445 ended. Only the pending case requests a dependency. A successful check permits one `start-quota` submission with the same arguments in a separate directory. Both original submission directories remain intact.

Recalculate the 24-hour budget from the actual saved step. Include startup, the full validation, checkpoint overhead and the closing scan. Select a stop after that validation, within the same following epoch. The revised window can contain at most the original number of updates. For example, after a save at 21,380, a stop at 25,400 uses 4,020 updates. At 13.2 seconds per update, with 7 h 30 min for validation and 100 minutes for startup and shutdown, that would use 23 h 54 min.

The same arguments with `start` request one continuation. Its records go in `after-PREVIOUS_JOB-retry-REFUSED_JOB`. The launcher rejects repeat submissions to this directory. A revised stop can differ from the illustrative allocation table. Recalculate the next continuation from its verified checkpoint.

### Validation checks before launch

The [original watchdog](https://github.com/swiss-ai/apertus-speculative-decoding/blob/9e4c133a5ee80953fb701405098aa63ae6db26b0/methods/dspark/train/train-node.sh#L124-L153) can interrupt a healthy pass after four hours because it sees only the start and finish of validation. [Job 816014](https://github.com/swiss-ai/apertus-speculative-decoding/blob/87f8d2746251485cfcf27a16ffdadfec3b387b1c/results/70b/dspark/thinking-data-20261204/recovery/816014/allocation-summary.json) completed one pass with [synchronized progress reporting](https://github.com/swiss-ai/apertus-speculative-decoding/blob/63a042b8aec786ad30023c0839c4ae05b47745df/methods/dspark/beverin/multi_epoch.py#L144-L158). It logged 42 events through batch 2,100. The launch revision includes this change and the watchdog regression tests. Confirm a progress event from rank zero after each 50 batches, a timeout if progress actually stops, retention of the verified epoch-end state on interruption, and exactly one finite result per epoch. Test a torn or non-finite metrics file and reject a changed completion record.

The [audit for a later final validation](../../../methods/dspark/beverin/audit_train.py) can accept an unchanged step at 112,570 when an interruption left epoch ten without a result. It checks the saved checkpoint against a new independent scan and requires the logged resume, a new held-out result for the same allocation, no optimizer updates and all ten matching epoch archives. [Recovery tests](../../../methods/dspark/train/thinking-on/test_epoch_results.py) cover missing, duplicate, stale and mismatched evidence. This audit was added after submission of 818837 and applies to a future launch using the updated source.

If Slurm reports a timeout, preemption or node failure during final validation, use the [launcher](../../../methods/dspark/train/thinking-on/launch-ten.sh) with `check validate-final INTERRUPTED_JOB MARKER_SHA256`. Pin the SHA-256 of `checkpoints/0/verified-finite.json` from that job. This path requires a finite save at step 112,570 with both rates at zero, nine recorded validations and no saved final result. A partial result needs separate inspection. The same arguments with `start` request one 10-hour allocation. Rank zero records all five file hashes when saving step 112,570. Before starting the servers, recovery matches an independent scan to those hashes and checks the cumulative training receipts. Training, rollback and in-job retries are disabled. The final audit requires unchanged checkpoint bytes. This recovery mode was added after submission of 819925 and does not alter that allocation.

## Check planned validation coverage

Does the distributed validation sampler cover the entire held-out split in every epoch? The [assembly report](../../../results/70b/dspark/thinking-data-20261204/recovery/4148251-comparison.json) records 274,948 rows. The trainer uses the fixed order of packs only for training. Its [validation path](../../../methods/dspark/train/thinking-on/pack_runtime.py) uses the original Speculators sampler, which can discard a tail smaller than the number of ranks. Check this separately before interpreting the validation metrics.

The [coverage check](validation_coverage.py) replays that sampler with each epoch's seed on all 32 ranks. It checks the 8,192-token limit, matching batch counts and unique row indices. The output identifies any tail left out. The sampler digest matches the one deployed in job 833308. The input is just the held-out sequence lengths in the same order as the Arrow export. The [ten replay results](../../../results/70b/dspark/thinking-on-10ep-20261222/validation-coverage.tsv) have no missing rows. Each epoch has 2,136 synchronized batches except epoch nine, which has 2,137. Compare the observed validation logs with these expectations before counting a completed evaluation.

To reproduce the replay, run the following from the repository root on a compute node with NumPy and PyTorch. Set `SPECULATORS` to the pinned trainer checkout used in the [launch script](../../../results/70b/dspark/thinking-on-10ep-20261222/833308/launch.sbatch). The input check rejects any change in sequence lengths or their order.

```bash
set -euo pipefail
p=experiments/train-70b/dspark-thinking-on-10ep-20261219
r=results/70b/dspark/thinking-on-10ep-20261222
root=/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04
file="$root/matched/allocation.tsv"
echo "d71648cb273f61689f37b5ddff8a3cfdf3acaf916439012f7b6d5437ab38ad9c  $file" | sha256sum -c -
awk -F '\t' '$1 == "validation" {print $6}' "$file" |
  python3 -B "$p/validation_coverage.py" "$SPECULATORS" /dev/stdin |
  diff -u "$r/validation-coverage.tsv" -
```

## Reproduce the schedule

Run `python schedule.py | diff -u schedule.json -` in this directory with NumPy (checked with 2.5.4). The [calculator](schedule.py) checks the archived assembly digest and ten distinct full permutations using only integer pack IDs. It does not read training examples, implement the trainer changes or submit jobs.

Run `python allocation_budget.py | diff -u allocation_budget.tsv -` for the original budget. Run `python allocation_budget.py --remaining | diff -u remaining_budget.tsv -` to reproduce the [updated budget](allocation_budget.py) from step 21,460. Each row lists inclusive global updates. A blank validation field means that the allocation contains no epoch boundary. Budget minutes round up within each row.
