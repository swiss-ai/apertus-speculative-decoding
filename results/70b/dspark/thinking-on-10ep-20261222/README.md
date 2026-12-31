# Apertus 1.5 70B DSpark · thinking-on · ten epochs

## Epoch two checkpoint

[Beverin job 833308](833308/accepted.txt) reached step 22,514 of 112,570 at 14:29:11 UTC on December 31, 2026. The trainer [marked the checkpoint finite](833308/epoch-2/training/verified-finite.json) at 14:30:27 UTC and began validation at 14:30:28 UTC. Both optimizer groups were on schedule at 0.0002424227197272197. The archive uses zero-based numbering, so the [saved state](833308/epoch-2/training/training_state.json) identifies epoch two as `epoch-1`.

The [training record](833308/epoch-2/training/training.json) covers 521 updates since the independently scanned checkpoint at 21,993. All 16,672 rank records matched the scheduled pack order. The first 1,696 also matched the preemption logs for the [53 unsaved updates](833308/restart/comparison.json). The segment used 63,774 thinking-on examples and 97,365,239 supervised tokens. Across the two passes, the run used 2,756,300 examples, 4,200,635,346 supervised tokens and zero thinking-off examples.

The [configuration](833308/epoch-2/training/config.json) matches the [earlier Beverin save](826445/finish/checkpoint-config.json) byte for byte. Compared with the [Clariden save](4346115/finish/checkpoint-config.json), only the recorded Transformers version changed, from `5.14.0.dev0` to `5.17.0`. The marker time precedes the confirmation in the log by one second. The [checkpoint writer](../../../../methods/dspark/beverin/checkpoint_ring.py) timestamps the marker before promoting the files, then reads the promoted marker and timestamps the confirmation.

All six saves passed. Logged training loss averaged 0.356655 and the largest gradient norm before clipping was 0.639336. From the first resumed update through the epoch boundary, the mean interval was 12.82 seconds including intermediate saves. The [manifest](833308/epoch-2/training/manifest.sha256) matches `provenance/833308-epoch-2-training` in project Store. It includes the [hash of the verification script](833308/epoch-2/training/verifier.sha256). The report records hashes of the first 521 lines from each rank log so later updates can be checked separately.

## Validation sampler coverage

The [sampler replay](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/README.md#check-planned-validation-coverage) on December 31, 2026 scheduled **all 274,948 held-out rows once in each of the ten epochs**. Across 32 ranks, that is 2,136 synchronized batches per epoch, except for 2,137 in epoch nine. The [epoch-one log reference](826444/epoch-1/validation/progress.json) identifies the archived trainer log and the hash of its validation prefix. That prefix reports 2,136 of 2,136 at completion. The last 50-batch progress message is at 2,100. Require the final metrics and validation record to confirm that a pass completed.

The [per-epoch counts and hashes](validation-coverage.tsv) come from CPU replay with Python 3.12.3, NumPy 2.5.4 and PyTorch 2.15.0+cpu. Only lengths from the verified allocation table entered the replay. The [script](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/validation_coverage.py) pins their digest and that of the deployed Speculators sampler. For each rank in ascending order, the hash covers all batch sizes followed by the row indices in iteration order, encoded as little-endian 32-bit integers. These are scheduled counts. The live training and validation results are recorded separately.

## Beverin continuation after 833308

Beverin [accepted request 833330](833330/accepted.txt) at 12:58:38 UTC on December 31, 2026. At submission it was waiting for job 833308 to exit successfully and had no nodes allocated. The [scheduler arguments](833330/sbatch-argv.json) specify `afterok:833308` with requeue disabled. The [24-hour request](833330/launch.sbatch) asks for 16 MI300A nodes with 64 GPUs and 32 training ranks, up to 1,536 GPU-hours.

Before submission, [step 22,081](833308/restart/verified-finite.json) passed the finite check and the [first 88 updates](833308/restart/comparison.json) matched the planned inputs. Fresh [placement probes](queue-20261231-1257.csv) for a full day estimated starts within one second of each other for 8, 12 and 16 MI300A nodes. These independent probes do not predict a dependent job's start time. Retain the full rank count.

The [command](833330/submit.cmd) uses [revision e1d4adad8](https://github.com/swiss-ai/apertus-speculative-decoding/commit/e1d4adad847a8f1f08bc4b716230505e9a2df27e) and pins the [parent script](833308/launch.sbatch). At startup, check the parent's actual saved step, audit, checkpoint hashes, learning rates, rank receipts and both epoch validations in the same recovery directory. The planned window is 25,401–31,355 (5,955 updates) if the parent reaches 25,400. The [dependency check](../../../../methods/dspark/train/thinking-on/ten_dependency.py) resolves the first update from the verified save. The [forecast](833330/forecast.txt) stops before epoch three ends at 33,771. The [manifest](833330/manifest.sha256) matches `provenance/833330-submission` in project Store.

## First checkpoint back on Beverin

[Job 833308](833308/accepted.txt) completed its first update at 12:38:04 UTC on December 31, 2026. On all 32 ranks, the [input comparison](833308/restart/comparison.json) matched the scheduled packs, fingerprints, counts and anchor counts for steps 21,994–22,046 to the [interrupted logs](4346115/finish/runtime.sha256). All 1,696 repeated rank inputs were outside the retained history. Step 22,047 reached pack 312319 on rank one at 12:49:09 UTC, the first update past the interruption.

| Mean over the 53 repeated updates | Clariden 4346115 | Beverin 833308 |
|---|---:|---:|
| Logged training loss | 0.354377 | 0.354642 |
| Gradient norm before clipping | 0.159092 | 0.139081 |

The checks cover scheduled inputs. The [anchor selection hook](../../../../methods/dspark/train/thinking-on/pack_runtime.py) records counts and the underlying sampler draws positions at random. Positions can differ across restarts, and accelerator arithmetic can also differ. To check the size of the change, take every consecutive window of 53 updates in the previous job’s 469 retained steps. Across those 417 windows, mean logged loss ranged from 0.351736 to 0.362849 and mean gradient norm from 0.111474 to 0.175393. Both repeat means fell within those ranges. The following 35 new updates averaged 0.357914 loss and 0.122454 gradient norm. These short training windows cannot establish quality on held-out data.

The first [finite marker](833308/restart/verified-finite.json) arrived at 12:57:20 UTC for [step 22,081](833308/restart/training_state.json). Both optimizer rates matched 0.00024358831710709317. The 88 updates before that save covered 10,754 thinking-on examples, 16,404,889 supervised tokens and zero thinking-off examples. Cumulative totals reached 706,592 rank updates, 2,703,280 examples and 4,119,674,996 supervised tokens. The [manifest](833308/restart/manifest.sha256) matches `provenance/833308-return` in project Store, which holds the script identified by the [verifier hash](833308/restart/verifier.sha256). The original training logs remain in the recovered run directory.

## Beverin restart at step 21,993

On December 31, 2026, Beverin [accepted job 833308](833308/accepted.txt) at 11:46:27 UTC and started it one second later. The [queue probes](queue-20261231.csv) gave almost identical start estimates for 8, 12 and 16 MI300A nodes. Keeping all 16 preserves 32 training ranks and two target GPUs per node. The 22 h 15 min window allows up to 1,424 GPU-hours. Slurm's estimates were much later than the actual start.

The [submission](833308/submit.cmd) uses [revision e1d4adad8](https://github.com/swiss-ai/apertus-speculative-decoding/commit/e1d4adad847a8f1f08bc4b716230505e9a2df27e) and the [same schedule](833308/schedule.json) of 112,570 updates. The [batch script](833308/launch.sbatch) starts from the [saved state](833308/resume-step.json) and [finite scan](833308/resume-scan.json) in the [independent recovery](4346809/finish/manifest.sha256). It verifies all five checkpoint files, 224 retained rank logs and the first validation. The batch host verified the input and saved a separate copy. Both checks must pass before training can start. This first allocation back on Beverin allows one attempt with automatic rollback disabled.

The first 53 updates replay the scheduled packs from 21,994 through 22,046. Step 22,047 is the first beyond the interrupted job's logs. Validate all 274,948 held-out rows at 22,514 before advancing into epoch three. The stop for this allocation is 25,400. The [submission manifest](833308/manifest.sha256) matches `provenance/833308-submission` in project Store. See the [handoff plan](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/README.md#return-to-beverin-from-the-scanned-copy).

## Two requests closed without a training update

Beverin [job 828188](828188/preflight/accounting.psv) ran for 19 seconds on 16 nodes on December 30, 2026. The [dependency check](828188/preflight/job.out) stopped it before training. The pinned window required step 21,467. Its predecessor saved [21,460](828188/preflight/saved-step.json), seven updates earlier. There was no training deployment for this job. The [manifest](828188/preflight/manifest.sha256) matches `provenance/828188-preflight` in project Store.

The owner requested a return to Beverin. At 10:54:39 UTC, a [pending-only cancellation](4346887/cancelled/cancel.cmd) released Clariden [request 4346887](4346887/cancelled/accounting.psv). It received zero nodes and zero seconds. The [saved state](4346887/cancelled/saved-step.json) in the independent recovery stayed at **21,993**. The [manifest](4346887/cancelled/manifest.sha256) matches `provenance/4346887-cancelled` in project Store. The next scheduled update remains 21,994.

## Clariden continuation from the recovered checkpoint

At 06:12:23 UTC on December 30, 2026, Clariden [accepted job 4346887](4346887/accepted.txt). The 16-node request uses 64 GH200 GPUs, with two training ranks and two target GPUs on each node. It was waiting for resources at collection. The [24-hour preemptable request](4346887/sbatch-argv.json) allows up to 1,536 GPU-hours. Immediately before submission, the forecast was 12:30 UTC for preemptable and 23:24 UTC for a protected 12-hour slot. The earlier start justified another attempt with preemption risk. The allocation has one attempt and no automatic requeue.

The [command](4346887/submit.cmd) and [batch script](4346887/launch.sbatch) use [revision 81e96838b](https://github.com/swiss-ai/apertus-speculative-decoding/commit/81e96838b7ac90751e9e5d7cf7adee6da1ebe15a) to resume [step 21,993](4346887/resume-step.json) in the independently [scanned copy](4346887/resume-scan.json). The [original interruption](4346115/finish/accounting.psv) and [recovery record](4346887/recovery.json) remain separate. The [input checks](4346887/clariden_resume.py) bind that copy to the [archived manifest](4346887/previous.sha256). They require all five checkpoint hashes, all 224 retained rank logs and the preceding epoch's validated weights before training.

The planned window covers 7,542 updates, beginning with the 53 lost updates from 21,994 through 22,046. Require exact scheduled packs on every rank. At 22,514, evaluate the second epoch on all 274,948 held-out rows. Then continue through 29,535 in epoch three if time permits. The [submission manifest](4346887/manifest.sha256) matches `provenance/4346887-submission` in project Store. The [training plan](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/README.md#continue-from-the-verified-save-at-21993) retains the ten-epoch, 112,570-update schedule.

## Independent recovery of step 21,993

[Clariden scan 4346809](4346809/finish/accounting.psv) completed on December 30, 2026 at 06:08:52 UTC in 187 seconds (0.21 GPU-hours). The [one-node diagnostic](4346809/launch.sbatch) ran [revision 08569c903](https://github.com/swiss-ai/apertus-speculative-decoding/commit/08569c9035ca7242db0f4975b7b74e8d503bd721). It [mounted the interrupted run read-only](4346809/finish/environment.toml) and copied the last saved state to a separate training directory. The [audit from 4346115](4346809/finish/interrupted-audit.json) still records the interruption. No optimizer updates ran during the scan.

- The [independent scan](4346809/finish/finiteness-scan.json) verified finite weights and optimizer state and computed hashes for all five files. The [original marker](4346809/finish/verified-finite.json) names job 4346115, step 21,993 and both scheduled rates of 0.00024382520525819909. The [first validation](4346809/finish/validated-epochs.json) and epoch-one model match the Beverin archive.
- The [recovery record](4346809/finish/recovery.json) distinguishes the observed history through 22,046 from the retained history through 21,993. Of the 224 rank files in the new copy, 192 match the earlier records byte for byte. The remaining 32 include the 469 saved updates from 4346115. All 53 unsaved updates remain in the original logs and must be repeated from 21,994.
- The [retained receipts](4346809/finish/segment-receipts.json) cover 703,776 rank updates, 2,692,526 thinking-on example presentations, 4,103,270,107 supervised tokens and 360,316,222 anchors. There are no duplicate updates or thinking-off examples. Another 521 updates lead to the epoch-two validation.
- Verify the [submission](4346809/manifest.sha256) and [recovery](4346809/finish/manifest.sha256) manifests in their respective directories. The [runtime hashes](4346809/finish/runtime.sha256) are relative to the study directory in project Store. The preserved evidence is in `provenance/4346809-submission` and `provenance/4346809-recovery`.

## Clariden preemption after the save at step 21,993

[Slurm preempted 4346115](4346115/finish/steps.psv) on December 30, 2026 at 05:24:51 UTC. The 16-node job used 91.32 GPU-hours. The [latest verified save](4346115/finish/verified-finite.json) is step **21,993** at 05:18:55 UTC, local step 10,736 in epoch two. Resume at **21,994** after an independent scan and receipt audit. There are 521 updates left before epoch two validation. No new validation ran.

- [469 saved updates](4346115/finish/retained-through-21993.json) covered 15,008 rank batches, 57,481 thinking-on examples and 87,581,414 supervised tokens. All 32 ranks matched their scheduled packs. The [522 observed updates](4346115/finish/observed-through-22046.json) reached 22,046. Exclude the last 53 updates from committed progress. Their batches must run again from the saved optimizer state.
- All 16 extraction servers received shutdown signals at 05:23:53 UTC. The 522 logged updates had zero training error records. After the connections closed, the trainer rejected pack 312319, scheduled at 22,047 on rank 1. No update for that pack was recorded. The [audit](4346115/finish/job-audit-summary.json) reports the interrupted Slurm step with return code 143. There was no numerical failure, rejected checkpoint or rollback.
- [Raw hashes](4346115/finish/runtime.sha256) cover 285 files relative to the study directory in project Store, including the full, untrimmed rank logs and original audit. The [manifest](4346115/finish/manifest.sha256) matches `provenance/4346115-finish`. Preserve this run and its unsaved tail intact. Any recovery copy should include only records through the independently verified checkpoint.

## Clariden continuation from step 21,524

Clariden [accepted job 4346115](4346115/accepted.txt) on December 30, 2026 at 03:59:13 UTC. It was running at collection on 16 GH200 nodes with 64 GPUs. The preemptable allocation allows up to 24 hours (1,536 GPU-hours) with one attempt and no automatic requeue. The [submission command](4346115/submit.cmd), [Slurm arguments](4346115/sbatch-argv.json), [allocated script](4346115/launch.sbatch) and [checkpoint checks](4346115/clariden_resume.py) correspond to [revision 3adcea0c7](https://github.com/swiss-ai/apertus-speculative-decoding/commit/3adcea0c7b15d5dda192b2c277c5d0a76ac60e63).

The [previous manifest](4346115/previous.sha256), [checkpoint scan](4346115/resume-scan.json) and [training state](4346115/resume-step.json) bind this request to the verified Clariden copy from job 4344824. The [plan](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/README.md#continue-the-verified-clariden-copy) targets updates 21,525–29,066, with the second full validation after 22,514. The [submission manifest](4346115/manifest.sha256) matches `provenance/4346115-submission` in project Store. Progress beyond step 21,524 requires checking training receipts and the next checkpoint.

## Verified through step 21,524 on Clariden

[Job 4344824](4344824/finish/accounting.psv) completed on December 30, 2026 at 03:52:59 UTC. The 16 GH200 nodes used 49.39 GPU-hours in 46 min 18 s. Accept the 64 updates in the isolated Clariden copy as the next part of the ten-epoch run. Resume that copy at **21,525** with both rates at 0.0002450877114271614. Preserve the [unchanged Beverin checkpoint](4344824/finish/original-after.json) at 21,460 for recovery. No validation fell within this test. The next one follows step 22,514, after another 990 updates.

- The [progress check](4344824/finish/progress.json) matched every scheduled pack for steps 21,461–21,524 on all 32 ranks. The [receipts](4344824/finish/segment-receipts.json) now cover 688,768 rank updates, 2,635,045 thinking-on examples and 4,015,688,693 supervised tokens. No thinking-off samples, replay or [rollback](4344824/finish/rollback-ledger.json) occurred. The [audit](4344824/finish/job-audit-summary.json) passed on the first attempt. The [scan](4344824/finish/finiteness-scan.json) verified the new model, optimizer, scheduler, configuration and training state.
- All 16 servers matched the target hashes. The [Clariden replay](4344824/finish/boundary-check.log) agreed on 7,214 of 7,978 answer tokens, versus [7,213 on Beverin](826445/finish/boundary-check.log). Both round to 90.4%. Mean logged loss was 0.35970 and mean gradient norm 0.15386, compared with 0.35980 and 0.16315 for the last 64 Beverin updates. Both fall within the rolling 64-update ranges for the last 448 Beverin updates (0.35392–0.36186 and 0.12760–0.18925). This is evidence of continuity across hardware. The calculations on CUDA and ROCm can differ in rounding.
- The first update took about 37 minutes from allocation. The 63 gaps between updates averaged 6.54 s and had a median of 5.99 s, including one periodic save. The final checkpoint was verified at 03:50:53 UTC. Fifteen extraction servers logged an engine exit during shutdown at 03:51:04 UTC. All 16 reported shutdown complete, and every Slurm step exited cleanly. The timing sample is short and excludes the final save, scan and epoch validation.
- The [manifest](4344824/finish/manifest.sha256) matches `provenance/4344824-finish` in project Store. The [verification script](4344824/finish/verifier.sha256) is retained there by hash. The [282 raw file hashes](4344824/finish/runtime.sha256) use the [recorded work directory](4344824/accepted.txt) as their root. The test ran in isolation as indicated by `trial_only`. The decision to continue from its output followed these checks.

## Clariden distributed test submitted

At 00:34:39 UTC on December 30, 2026, Clariden [accepted job 4344824](4344824/accepted.txt) for 16 nodes and 64 GPUs on the preemptable partition. It was pending when the submission was recorded. The request allows up to 2 h 30 min with no automatic requeue. The [launcher](4344824/launch.sbatch) and [copy step](4344824/clariden_stage.py) belong to [revision 783798d12](https://github.com/swiss-ai/apertus-speculative-decoding/commit/783798d12032a40bfc1a10a9e09fd02871b520a6).

The [test plan](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/README.md#distributed-clariden-test-from-step-21460) covers updates 21,461–21,524 in a separate work area. The [resume scan](4344824/resume-scan.json) and [restore evidence](4344824/restore.sha256) refer to the same step 21,460 checkpoint. The [submission manifest](4344824/manifest.sha256) matches `provenance/4344824-submission` in project Store. This submission records no new production progress.

## Clariden restored the checkpoint on four GPUs

On December 30, 2026, [job 4342882](4342882/finish/accounting.psv) completed on one GH200 node at 00:22:02 UTC in 12 min 38 s (0.84 GPU-hours). The run stayed read-only. Production remains at step 21,460 of 112,570.

- The [new scan](4342882/finish/finiteness-scan.json) matched all five files in the [Beverin scan](826445/finish/finiteness-scan.json). The [target check](4342882/finish/target-check.txt) passed. The initial import of `datasets` failed as anticipated. The [launcher](4342882/finish/launch.sbatch) installed the [eight pinned wheels](4342882/finish/wheels.sha256) locally on the node.
- All four ranks ([0](4342882/finish/restore-0.json), [1](4342882/finish/restore-1.json), [2](4342882/finish/restore-2.json), [3](4342882/finish/restore-3.json)) each restored 36 Muon and 26 AdamW state entries. Rank 0 verified that the 62 gathered trainable tensors exactly matched the checkpoint. Both optimizers have a learning rate of 0.00024525999371887477 for update 21,461. The [next 32 packs](4342882/finish/inputs.json) match the frozen schedule. The [synthetic resume check](4342882/finish/synthetic.json) covered all ten epochs and four interruptions.
- The [finish manifest](4342882/finish/manifest.sha256) matches `provenance/4342882-restore` in project Store. The [raw log hashes](4342882/finish/logs.sha256) refer to the submission directory in [accepted.txt](4342882/accepted.txt). The test did not exercise distributed extraction, real optimizer updates or validation.

## Clariden restore check submitted

At 20:38:36 UTC on December 29, 2026, Clariden [accepted job 4342882](4342882/accepted.txt) for one debug node with four GPUs and a limit of 25 minutes. The [script](4342882/launch.sbatch) and [source revision](4342882/REVISION) are bound by the [submission record](4342882/sbatch-argv.json) and [payload](4342882/PAYLOAD.sha256). The [requested test](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/README.md#clariden-restore-check-at-step-21460) uses a read-only mount for the existing run. No production optimizer update or change to job 828188 was requested.

The [input scan](4342882/resume-scan.json) matches the original [Beverin scan](826445/finish/finiteness-scan.json) at step 21,460. The [target hashes](4342882/target.sha256) match all five files in the previous training deployment. The [submission manifest](4342882/manifest.sha256) covers the evidence in `provenance/4342882-submission` in project Store. The job was pending at collection. The next production update remains 21,461.

## Continuation submission blocked by scratch quota

At 19:20 UTC on December 29, 2026, the [resume checks](rejected-20261229T192034Z/resume.json) passed for step 21,460. The [request](rejected-20261229T192034Z/sbatch-argv.json) for a revised 24-hour window through 25,400 specified `afterany:828188`. The [batch script](rejected-20261229T192034Z/launch.sbatch) would have checked the old job's outcome and the checkpoint again before training.

CSCS [rejected the submission](rejected-20261229T192034Z/sbatch-result.json) because the Slurm client enforced the personal Capstor scratch file quota. The [quota snapshot](rejected-20261229T192034Z/quota.txt) showed 1,324,182 files against a soft quota of 1,000,000. The command returned 1 with no job ID. The [queue](rejected-20261229T192034Z/queue.psv) and [accounting](rejected-20261229T192034Z/accounting.psv) snapshots showed only the existing 828188 for this run. The rejected submission consumed no GPU time. Training remained at the [verified step 21,460](826445/finish/final-training-state.json).

The [manifest](rejected-20261229T192034Z/manifest.sha256) covers the rejected launch and the evidence collected at 19:21 UTC. The project store retains the original submission directory and a copy in `provenance/rejected-20261229T192034Z`. Check the quota, active jobs, submission records and latest audited step before any new request.

## Verified through step 21,460

[Beverin job 826445](826445/finish/accounting.psv) finished successfully at 19:09:49 UTC on December 29, 2026. The trainer reached its time limit for updates and [saved step 21,460](826445/finish/final-training-state.json), seven updates before its target. This is **90.64% of epoch two** and **19.06% of the ten-epoch schedule**. The [scheduled job 828188](828188/launch.sbatch) requires step 21,467, so that job cannot resume this checkpoint. The first missing update is 21,461.

- The [independent scan](826445/finish/finiteness-scan.json) found finite model and optimizer state. Both learning rates are 0.000245259993719 for the next update. The [job audit](826445/finish/job-audit-summary.json) and [rollback ledger](826445/finish/rollback-ledger.json) confirm one attempt, no errors and no rollbacks.
- The [cumulative receipts](826445/finish/segment-receipts.json) cover 686,720 rank updates, 2,627,235 example presentations, 4,003,706,591 supervised tokens and 351,583,846 anchors. All examples were thinking-on. No updates were replayed.
- The [progress record](826445/finish/progress.json) covers 6,177 new updates and 71 verified saves. The mean interval including periodic saves was 13.11 seconds. The job used 1,500.66 GPU-hours in 23 h 26 min 52 s. The first five allocations used 5,595.20 GPU-hours in total.
- A revised stop at step 25,400 would leave 1,054 updates to finish epoch two and 2,886 updates in epoch three. At 13.4 seconds per update, 7 h 30 min for validation and 100 minutes for startup and shutdown, the 3,940 updates and validation would take 23 h 49 min 56 s.
- Verify the [finish manifest](826445/finish/manifest.sha256) in its directory and [runtime hashes](826445/finish/runtime.sha256) in the run directory on Beverin. The project store holds `provenance/826445-finish/verify-826445.py`.

## Second validation queued

At 12:51 UTC on December 28, 2026, [Beverin accepted 828188](828188/accepted.txt) with [`afterok:826445`](828188/sbatch-argv.json). Both jobs were pending. Job 826445 was waiting for priority at step 15,283. The two allocations use 16 MI300A nodes each and run in sequence.

- [Job 826445](826445/launch.sbatch) targets step 21,467. [Job 828188](828188/launch.sbatch) requires that exact stop, a successful exit, the checkpoint scan and the [epoch-one validation record](826444/epoch-1/validation/validation.json). Before training, it rechecks the archived weights and all five files for the resume.
- The [sixth allocation](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/allocation_budget.tsv) covers 1,047 updates to step 22,514, the second held-out pass and 3,060 updates to step 25,574. The [last measured rate](826444/finish/progress.json) and [validation duration](826444/epoch-1/validation/progress.json) imply about 22 h 28 min with one hour for startup and 40 minutes for shutdown. The [request](828188/forecast.txt) allows 24 hours.
- [Revision d530b3616](https://github.com/swiss-ai/apertus-speculative-decoding/commit/d530b36162946d8042f41e069a897ac2f35b9fa8) adds checks for a validation window. The [trainer revision and patch](828188/source.json), data, 32 ranks, pack order and learning-rate schedule are unchanged. Verify the [submission manifest](828188/manifest.sha256) in its directory and the [source and input hashes](828188/inputs.sha256) on Beverin.

## Verified through step 15,283

[Job 826444](826444/finish/accounting.psv) finished at 11:46:12 UTC on December 28, 2026. It reached [step 15,283](826444/finish/final-training-state.json) after the first validation and 4,026 updates in epoch two. This covers **35.76% of epoch two** and **13.58% of the full schedule**. Slurm released the dependency on [826445](826445/accepted.txt). At 12:41 UTC it was waiting for priority, with a target of step 21,467.

- The [checkpoint scan](826444/finish/finiteness-scan.json) found finite weights and optimizer state. Both rates for the next update are 0.00026188792678. The [audit](826444/finish/job-audit-summary.json) and [ledger](826444/finish/rollback-ledger.json) show one attempt, no errors and no rollbacks.
- The [cumulative receipts](826444/finish/segment-receipts.json) verify 489,056 rank updates, 1,870,725 thinking-on example presentations, 2,852,030,748 supervised tokens and 250,385,459 sampled anchors, with no thinking-off examples or replays. In epoch two the 8,192-token pack 17,729 reached rank 12 at step 11,476.
- The [progress record](826444/finish/progress.json) covers 4,107 updates. The mean interval was 12.66 seconds over 4,105 intervals including periodic saves. The interval from 11,257 to 11,258 includes validation and is reported separately. The job used 1,395.88 GPU-hours in 21 h 48 min 38 s, bringing the four allocations to 4,094.54 GPU-hours.
- Check the [finish manifest](826444/finish/manifest.sha256) in its own directory and the [runtime hashes](826444/finish/runtime.sha256) in the run directory on Beverin. The project store holds `provenance/826444-finish/verify-826444.py`.

### Node availability on December 28

At 12:41 UTC Slurm estimated a December 29 start at 11:25 UTC for the existing 16-node job. The [same queue checks](README.md#node-count-check) projected 08:56 for a fresh eight-node MI300A request, 12:33 for ten nodes, 12:42 for twelve and 14:18 for sixteen. An eight-node MI200 request projected 11:05. Shortening a new 16-node request to six hours did not improve its estimate.

The eight-node MI300A estimate was 2 h 28 min earlier. To fit the same 6,184 updates in one day with the planned startup and shutdown margins, a smaller layout would still need to sustain 13.00 seconds per update. The verified 16-node run averaged 12.66 seconds. No eight-node layout has passed the memory, 32-rank replay and throughput checks. We kept 826445 in the queue. All start times are estimates.

## Epoch 1 validation and start of epoch 2

Beverin job 826444 [completed the first validation](826444/epoch-1/validation/progress.json) at 21:32:07 UTC on December 27, 2026. The pass took **6 h 21 min 37 s**. Rank zero reported progress every 50 batches through batch 2,100, with 42 reports in order. The trainer recorded one set of finite metrics and no optimizer updates during validation.

| Held-out metric | [One-epoch baseline](../thinking-data-20261204/recovery/816014/val_metrics.json) | [Epoch 1 of 10](826444/epoch-1/validation/val_metrics.json) | Change |
|---|---:|---:|---:|
| Greedy tokens per block | 4.1564 | 3.9485 | −0.2079 |
| Expected tokens per block under rejection sampling | 4.0486 | 3.8385 | −0.2101 |
| Acceptance rate under rejection sampling | 59.56% | 57.20% | −2.36 pp |
| Greedy token accuracy | 61.22% | 59.01% | −2.21 pp |
| Loss | 0.44242 | 0.46580 | +0.02338 |

Both block lengths include the verifier’s bonus token. The first epoch finished 5.00% below the baseline on greedy length. Accuracy was lower at each of the eight draft positions. Both runs used the same held-out split, with different training pack orders, peak learning rates and decay horizons. The [baseline](../thinking-data-20261204/recovery/808630/run.yaml) peaked at 0.0006 and reached zero at this step. The [ten-epoch schedule](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/schedule.json) peaked at 0.0003 and retained 0.000272726. Continue to compare checkpoints under this schedule and keep the existing serving head.

All 32 ranks [finished update 11,258](826444/epoch-1/validation/through-11258.json) at 21:32:29 UTC using the first row of the epoch-two permutation. That update consumed 117 thinking-on examples and 189,450 supervised tokens. The linked receipt covers updates 11,177–11,258. Subtract the [first 81 updates](826444/epoch-1/training/training.json) for the first epoch-two update alone.

The [validation record](826444/epoch-1/validation/validation.json) binds the result to the checkpoint and the model hash computed by the trainer. Check the [manifest](826444/epoch-1/validation/manifest.sha256) in its own directory. The progress record gives the size and SHA-256 of the log prefix through the start of epoch two. The verification scripts are in `provenance/826444-epoch-1-validation` under the study directory on Beverin.

## First epoch checkpoint

[Job 826444](826444/epoch-1/training/training.json) finished update **11,257 of 112,570** at 15:09:19 UTC on December 27, 2026. The trainer verified and [archived the epoch](826444/epoch-1/training/verified-finite.json) at 15:10:30 UTC, then started the first held-out validation. This checkpoint covers 10% of the optimizer schedule. Both rates for update 11,258 are 0.00027272555969.

The first 81 updates of 826444 consumed 9,904 examples and 14,952,561 supervised tokens. With the [step 11,176 receipts](820251/finish/segment-receipts.json), the first epoch covers all 360,224 scheduled rank updates, 1,378,150 thinking-on examples, 2,100,317,673 supervised tokens and 184,426,143 sampled anchors. There were no thinking-off examples or replayed updates. The mean logged training loss over these last 81 updates was 0.38462.

The [snapshot](826444/epoch-1/training/manifest.sha256) includes the [admission record](826444/epoch-1/training/runtime-admission.json), [full-length replay](826444/epoch-1/training/boundary-check.log), configuration and checkpoint state. The model in `checkpoints/epochs/epoch-0` shared the active file at validation start. To reproduce the receipt hashes, take the first 81 complete lines, including newlines, from each named file in `deployments/826444`. The project store retains `provenance/826444-epoch-1-training/verify_training.py`. The independent checkpoint scan runs at the end of the allocation.

## First validation and the next two allocations

[Job 826444](826444/accepted.txt) started at 13:57:34 UTC on December 27, 2026, 23 seconds after submission. Its [resume check](826444/resume.json) linked the active state to the [step 11,176 scan](820251/finish/finiteness-scan.json). The batch node logged `DSPARK_TEN_RESUME_OK` with `all_files_hashed=true` and both saved rates in `training/logs/dspark-70b-opb70b-on-10ep-dec22-826444.out`. The [script](826444/launch.sbatch) requests 81 updates to finish training epoch one, a full validation and 4,026 updates in epoch two, through **step 15,283**.

Slurm accepted [job 826445](826445/accepted.txt) with [dependency `afterok:826444`](826445/sbatch-argv.json). Its [forecast](826445/forecast.txt) covers 6,184 more updates through **step 21,467** if 826444 reaches its target. The batch node must match the actual predecessor script to the digest in the [submission command](826445/submit.cmd) and verify the predecessor's checkpoint and scan before continuing. A successful early stop within epoch two changes the first new update. A failed predecessor blocks this job.

Both requests use the [same revision](https://github.com/swiss-ai/apertus-speculative-decoding/tree/bb21a20ccbe049383f72f226e14fe41bbc6f812c/methods/dspark/train/thinking-on) as 820251 and retain 32 ranks on 16 MI300A nodes. Each requests 24 hours at 64 GPUs, up to 1,536 GPU-hours. The [budget](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/allocation_budget.tsv) allows 13 seconds per update, 7 h 30 min for the first validation, one hour per startup and 40 minutes per shutdown. The [826444](826444/manifest.sha256) and [826445](826445/manifest.sha256) manifests include the scripts retrieved from Slurm and the frozen input digests.

## Verified through step 11,176

On December 27, 2026, [job 820251](820251/finish/accounting.psv) saved **11,176 of 112,570 updates**. This covers 99.28% of epoch one and 9.93% of the ten-epoch schedule. The first validation on 274,948 held-out rows follows update 11,257. Neither continuation reached that boundary.

| Beverin job | Verified updates | Elapsed | Allocated GPU-hours | Mean seconds per update | Mean logged loss over last 100 updates |
|---|---:|---:|---:|---:|---:|
| [819925](819925/finish/progress.json) | 641–6,824 | 22 h 41 min 16 s | [1,452.02](819925/finish/accounting.psv) | 12.63 | 0.40867 |
| [820251](820251/finish/progress.json) | 6,825–11,176 | 16 h 25 min 49 s | [1,051.54](820251/finish/accounting.psv) | 12.74 | 0.38511 |

The intervals between successive updates include periodic saves. GPU-hours use the full Slurm elapsed time at 64 GPUs per job. The total with the [pilot](818837/finish/accounting.psv) was 2,698.67 GPU-hours. The loss column measures training on different batches. It cannot establish a change in held-out quality.

- The [first scan](819925/finish/finiteness-scan.json) and [second scan](820251/finish/finiteness-scan.json) found finite weights and optimizer state. Both jobs rehashed all five files before resuming. They restored the two rates from their predecessors and reached their planned stops. The [latest marker](820251/finish/verified-finite.json) gives 0.00027294360447 for both rates at update 11,177.
- The [step 6,824](819925/finish/segment-receipts.json) and [step 11,176](820251/finish/segment-receipts.json) receipts agree with the planned pack order. Through step 11,176, all 357,632 rank updates covered 1,368,246 thinking-on examples, 2,085,365,112 supervised tokens and 183,099,044 sampled anchors, with zero thinking-off examples, replays or [rollbacks](820251/finish/rollback-ledger.json). Rank 27 consumed the full 8,192-token pack 17,729 at update 9,304 in production.
- Both [819925](819925/finish/job-audit-summary.json) and [820251](820251/finish/job-audit-summary.json) completed in a single attempt. Check each `finish/manifest.sha256` from its own directory. The [819925](819925/finish/runtime.sha256) and [820251](820251/finish/runtime.sha256) runtime checksums cover the raw receipts, the node 0 training log for each job, hostnames, teacher provenance and full audits relative to the run directory on Beverin. The project store retains each verification script at `provenance/JOB-finish/verify-JOB.py` under the study directory.

## First restart verified

[Job 819925](819925/startup.json) started on 16 MI300A nodes at 17:20:06 UTC on December 25, 2026. The batch node rehashed the five files in the [step 640 scan](818837/finish/finiteness-scan.json). All 16 teacher checksums matched, and the 8,192-token replay returned matching token IDs and finite hidden states. The trainer restored both learning rates at 0.0001706667 and skipped 640 batches on the full 112,570-update schedule.

All 32 ranks finished **update 641** at 18:15:06 UTC, 55 minutes after allocation. Updates 641–642 covered 252 thinking-on examples and 372,337 supervised tokens with zero replays. The snapshot includes the pack order hashes for update 641, the first two updates together and update 647. For each range, hash the [epoch-one pack IDs](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/schedule.py) as little-endian uint32 values in update order, then rank order. At 18:16:34 UTC all ranks had reached 647 and the saved checkpoint was still 640. This startup record establishes the restart only. Use the closing audit and independent checkpoint scan for the final step and handoff.

## Node count check

At 23:42–23:43 UTC on December 24, 2026, the projected start for **819925** was over 19 hours earlier than the earliest new eight-node request. We retained 819925 and its dependent 820251. Both were pending at step 640. These estimates can change.

| Beverin request | Nodes | Wall time | Estimated start, UTC |
|---|---:|---:|---|
| 819925, already queued on mi300 | 16 | 24 h | Dec 25 16:38:33 |
| New mi300 | 16 | 24 h or 6 h | Dec 26 12:36:41 |
| New mi300 | 10 or 12 | 24 h | Dec 26 12:36:41 |
| New mi300, default or TPX | 8 | 24 h or 6 h | Dec 26 11:54:11 |
| New mi200 | 8 | 24 h | Dec 27 03:53:44 |

We used `TZ=UTC squeue -j 819925,820251 -o '%i %T %S %R %E'` for existing jobs. For each new shape we used `TZ=UTC sbatch --test-only -A infra01 -p mi300 -N 8 --ntasks-per-node=1 --gpus-per-node=4 --exclusive --time=24:00:00 --no-requeue --wrap=true` with the corresponding node count and time. The mi200 check requested eight GPUs per node. The TPX checks replaced the GPU count with `--constraint=amdgpu_tpx`. These scheduler queries consumed zero GPU-hours.

Eight nodes with two training ranks each would give 16 packs per update. The [sampler](../../../../methods/dspark/train/thinking-on/pack_runtime.py) rejects that layout because the run requires 32 ranks. We estimated memory for an alternative with one trainer per GPU and two GPUs also running the teacher. Even the lighter of the two possible pairings exceeded 128 GiB on at least one GPU in **2,047 of 2,065** active node samples. The peak estimate was 148.33 GiB. This projection adds separate memory readings from [pilot 818837](818837/finish/progress.json). No eight-node training was run.

The [per-node counts and input hashes](placement-20261224.csv) refer to `logs/gpu-818837-node*.csv` in the run directory. For each complete four-device timestamp, use the used MiB field immediately after the 131,072 MiB capacity. Include samples with at least 65 GiB on each teacher device (0, 1) and 32 GiB on each training device (2, 3) to exclude startup and teardown. For readings `t0,t1,a,b`, compute `min(max(t0+a,t1+b), max(t0+b,t1+a))` for the best pairing and `a+b` for two trainers together. The latter peaked at 111.17 GiB. [Beverin TPX](https://docs.cscs.ch/clusters/beverin/#gpu-partitioning-on-mi300a-nodes) could place two trainers on separate logical GPUs sharing one APU. Memory, communication, numerical behavior and speed in that layout remain untested.

### Memory observations from three continuations

Using [the same pairing calculation](README.md#node-count-check) on [48 logs from the next three jobs](placement-20261228.csv), the lighter pairing still exceeded 128 GiB on at least one device in **45,901 of 45,922 training samples**. The peak projection was 150.72 GiB. The estimate adds memory used on separate devices. No eight-node training was attempted. Pairing two trainers instead peaked at 109.61 GiB in these jobs. That leaves the shared device's compute throughput, host memory pressure and numerical behavior unverified.

| Job | Phase | Active node samples | Best pairing above 128 GiB | Peak GiB |
|---|---|---:|---:|---:|
| [819925](819925/finish/progress.json) | Training | 19,293 | 19,280 | 150.72 |
| [820251](820251/finish/progress.json) | Training | 13,731 | 13,727 | 149.23 |
| [826444](826444/finish/progress.json) | Training | 12,898 | 12,894 | 147.81 |
| [826444](826444/epoch-1/validation/progress.json) | Validation | 6,063 | 3,150 | 133.18 |

For each node, apply the pilot's four-device activity thresholds between the first and last new updates in its job's progress record, inclusive. Separate the [validation interval](826444/epoch-1/validation/progress.json) using its UTC start and completion times, also inclusive. One sample represents one node at one timestamp, roughly every minute. The CSV includes the SHA-256 of each source in the run's `logs/` directory.

At 13:04 UTC on December 28 the scheduler no longer showed a start estimate for 826445. Fresh 24-hour MI300A requests for 8, 10, 12 or 16 nodes all projected 16:12 UTC on December 29. The eight-node TPX estimate was the same. The six-hour 16-node estimate was 16:24 UTC. The eight-node MI200 estimate was 11:05 UTC on a different, unverified GPU layout. We retained the two existing MI300A jobs.

### Eight-node memory estimate through step 21,460

We kept 16 nodes for the [proposed continuation](rejected-20261229T192034Z/launch.sbatch). The [scratch quota rejection](rejected-20261229T192034Z/sbatch-result.json) concerns the file count in personal scratch space. Reducing the node count would leave that problem in place.

With the current [two training ranks per node](../../../../methods/dspark/train/train-node.sh), 16 nodes give the required 32 ranks. An eight-node layout would need four ranks on each node alongside the teacher. The [memory estimates for four continuations](placement-20261229.csv) cover 65,985 training samples and 6,063 validation samples. They add readings from separate devices in 16-node runs. No eight-node allocation was used.

- Sharing two teacher devices with two additional trainers exceeded 128 GiB on at least one device in 65,953 training samples, even with the better pairing. [Job 826445](826445/finish/progress.json) accounted for 20,052 of the exceedances in 20,063 samples.
- Pairing two trainers on each of the other two devices gave a peak sum of 109.61 GiB per pair. Subtracting the memory for an additional pair from the same node's available memory left at least 33.39 GiB in the matched samples. The estimate excludes extra CPU workers, additional hidden states and any peaks between readings.
- [Beverin TPX](https://docs.cscs.ch/clusters/beverin/#gpu-partitioning-on-mi300a-nodes) exposes three logical GPUs per APU with shared memory. Each has two accelerator dies, compared with six for a default GPU. This estimate cannot establish numerical equivalence or throughput. The [replay and timing checks](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/README.md#choosing-the-node-count) still apply.

Use the same active samples and phases as above. Match each `training/runs/opb70b-on-10ep-dec22/logs/gpu-JOB-nodeN.csv` timestamp to the nearest `training/logs/mem-JOB-nodeN.log` reading from that node within five seconds, preferring the earlier timestamp on a tie. Require the same phase and update interval. All samples matched. For trainer readings `a,b` in MiB, the projected remaining memory in MiB is `1024 × avail_gb − a − b`. The CSV records each input digest, counts and extrema by job, phase and node.

## Next segment queued behind 819925

Beverin [accepted job 820251](820251/accepted.txt) on December 23, 2026 at 10:14 UTC with [Slurm dependency `afterok:819925`](820251/sbatch-argv.json). At submission 819925 was waiting for priority, with the last verified checkpoint at step 640. The dependency permits only a successful predecessor to release job 820251. If 819925 fails, inspect the failed allocation and the blocked dependency before any recovery.

The [forecast](820251/forecast.txt) assumes 819925 reaches step 6,824. At 13 seconds per update, steps 6,825–11,176 need 15 h 43 min of training. One hour of startup and a 40-minute shutdown margin bring the estimate to 17 h 23 min. The [18-hour request](820251/launch.sbatch) covers 16 nodes and 64 GPUs, at most 1,152 allocated GPU-hours. Stopping 81 updates before the epoch boundary leaves the complete validation pass for a later allocation.

The [launcher](https://github.com/swiss-ai/apertus-speculative-decoding/tree/bb21a20ccbe049383f72f226e14fe41bbc6f812c/methods/dspark/train/thinking-on) pins the predecessor script retrieved from Slurm. The batch node reads the actual step and scan digest from 819925's receipts, checks the audited state and rehashes all five files before extraction. If 819925 saves early, the successor resumes from the first missing update and may itself stop short of 11,176. The [input digests](820251/inputs.sha256), [submission receipt](820251/sbatch-result.json) and [archive manifest](820251/manifest.sha256) identify the expected inputs and the script Slurm accepted.

## First continuation submitted

Beverin [accepted job 819925](819925/accepted.txt) at 06:50:10 UTC on December 23, 2026. Slurm showed a priority wait at collection time. Its displayed start and end times are estimates. The [request](819925/sbatch-argv.json) covers one 24-hour allocation of 16 nodes and 64 GPUs, up to 1,536 allocated GPU-hours. Slurm requeue is disabled.

The [accepted script](819925/launch.sbatch) uses the same run directory, thinking-on data, model, training configuration and ten-epoch schedule. It targets updates **641–6,824** with a 40-minute shutdown margin. The [submission check](819925/resume.json) verified the [predecessor scan digest](818837/finish/finiteness-scan.json), marker, file sizes, small file hashes and both learning rates. The batch node must hash all five checkpoint files before extraction starts. Check the resume log and all 32 update 641 records after startup.

The [source revision](https://github.com/swiss-ai/apertus-speculative-decoding/tree/35fa7fe83ae73b64f2b143756a79a166e79f34d0/methods/dspark/train/thinking-on), [trainer identity](819925/source.json), [input hashes](819925/inputs.sha256) and [submission manifest](819925/manifest.sha256) reproduce this allocation. Its [submission receipt](819925/sbatch-result.json) is stored separately from the pilot under `after-818837` on Beverin.

## First segment completed

[Beverin job 818837](818837/finish/accounting.psv) ran from December 22 at 22:55:39 to December 23 at 01:58:34 UTC, using 195.11 allocated GPU-hours. It [saved step 640](818837/finish/final-training-state.json) of 112,570 and exited successfully at the requested stop. That covers 5.69% of epoch one and 0.57% of the ten-epoch run. The first held-out evaluation follows step 11,257.

- The [independent scan](818837/finish/finiteness-scan.json) found finite weights and optimizer state. The [checkpoint marker](818837/finish/verified-finite.json) records both learning rates at 0.000170666667 for update 641. The [job audit](818837/finish/job-audit.json) found one attempt and no errors. The [ledger](818837/finish/rollback-ledger.json) records zero rollbacks.
- All [20,480 rank updates](818837/finish/pilot-receipts.json) match the planned order with zero replays. They cover 78,330 thinking-on examples, 119,326,202 supervised tokens and 10,485,106 sampled anchors. All thinking-off counts are zero.
- [Logged training loss](818837/finish/progress.json) averaged 1.123 over the first 100 updates and 0.727 over the last 100. All 640 logged losses and gradient norms were finite. Between the first and last complete receipts, the mean interval was 12.799 seconds including periodic saves. Budgeting 13 seconds per update still allows 6,184 further updates in 24 hours with one hour for startup and 40 minutes for shutdown.
- Before training, [the full-length replay](818837/finish/boundary-check.log) returned identical token IDs and finite hidden states. The [ten-epoch restart test](818837/finish/runtime-admission.json) used synthetic data. Pack 17,729 is due in production at update 9,304 on rank 27.
- The [finish manifest](818837/finish/manifest.sha256) covers the archived runtime configuration, trainer and extraction commands, patches, hashes and metrics. The [raw file checksums](818837/finish/runtime.sha256) are relative to the run directory on Beverin. The project store retains the verification script at `provenance/818837-finish/verify-818837.py` under the study directory below.

## First submission

Beverin [accepted job 818837](818837/accepted.txt) at 15:19:04 UTC on December 22, 2026. The submission snapshot was pending priority. Its start and end times were scheduler estimates. The [one-shot receipt](818837/sbatch-result.json) covers one six-hour allocation of 16 MI300A nodes, four GPUs per node. Slurm requeue is disabled. The launcher submitted no successor.

The [Slurm script](818837/launch.sbatch) matches the script retrieved from Slurm by job ID and the digest in the [submission arguments](818837/sbatch-argv.json). It requests a fresh start with a planned stop at **update 640 of 112,570**. The ten-epoch learning rate peaks at 0.0003 after 1,125 updates. The [plan](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/README.md) describes the validation and restart criteria.

The separate [one-epoch baseline](https://github.com/swiss-ai/apertus-speculative-decoding/tree/87f8d2746251485cfcf27a16ffdadfec3b387b1c/results/70b/dspark/thinking-data-20261204/recovery#validation-completed) remains at step 11,257. The mixed arm has its own run directory. This launch reads only the thinking-on partition of [assembly 4148251](../thinking-data-20261204/recovery/4148251-comparison.json).

## Reproducibility

- The [launch revision](https://github.com/swiss-ai/apertus-speculative-decoding/tree/bc8443ca75d230a8c2a07577ffa867f9802ada29/methods/dspark/train/thinking-on) and [branch](818837/BRANCH) identify the deployed code. [Source checks](818837/source.json) bind the trainer checkout and patch to the [payload manifest](818837/PAYLOAD.sha256), which includes the schedule, scripts and revision.
- The [archive and input digests](818837/inputs.sha256), [dataset manifest](818837/dataset-manifest.json) and [environment](818837/environment.toml) identify the protected inputs. The [submission manifest](818837/manifest.sha256) can be verified with `sha256sum -c manifest.sha256` inside `818837`.
- Under `/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04/ten-epoch-dec22` the project store holds the source archive in `provenance` and the new run in `training/runs/opb70b-on-10ep-dec22`. Checkpoints, full logs and per-rank optimizer receipts remain there. Restricted inputs stay on the cluster.
- Before any production updates, the [in-job checks](../../../../methods/dspark/train/thinking-on/admit-ten.sh) require matching teacher files on every node, the pinned trainer's synthetic restart test and a separate hidden-state request for pack 17,729. The expected returned shape is 8,192 × 6 × 8,192 with finite values and identical token IDs.
- At each continuation, compare the logged skip count, both optimizer rates and all 32 pack IDs at the first new update with the [full schedule](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/schedule.py). After an epoch boundary, match the held-out metrics to the archived weights and verify the next epoch’s permutation.
