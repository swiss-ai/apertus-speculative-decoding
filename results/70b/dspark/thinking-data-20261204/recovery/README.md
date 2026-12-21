# Apertus 1.5 70B DSpark training recovery

**December 21, 2026.** The thinking-on drafter completed its single training epoch and [passed validation](816014/allocation-summary.json) at **11,257 updates**. Held-out loss was **0.4424** and greedy accepted length was **4.1564 tokens per block** including the verifier's bonus token. The [fresh ten-epoch plan](https://github.com/swiss-ai/apertus-speculative-decoding/tree/151cd2d53ec78e77031f292c91afb5e9929d0858/experiments/train-70b/dspark-thinking-on-10ep-20261219) remains at **0 of 10 epochs started**. The mixed arm stayed at step 528.

## Matched data

Clariden finished 256 source parts, including the replacement for part 125 in job 4139985. Assembly job 4148251 built two matched datasets with 1,378,150 training examples, 2,842,344,666 input tokens and 2,100,317,673 supervised tokens each. The common validation split contains 274,948 rows. Each arm requires 11,257 optimizer updates with 32 ranks. The [assembly report](4148251-comparison.json) records the data hashes and selection counts.

The half-off target was infeasible under the matched token budgets. The mixed dataset uses 331,234 thinking-off examples (24.03%), accounting for 235,812,985 supervised tokens (11.23%). Both fractions cleared the campaign's 10% floor. All regenerated examples came from Clariden.

## Why training stopped

Beverin jobs 800867 (thinking-on) and 800868 (mixed) failed on December 11. Both attempts in each allocation stopped on rank 1 at optimizer update 555, pack 17729. Dataset row 1337381 had 8,192 input tokens. Speculators also requested one decode token for hidden-state extraction. The extraction server rejected the 8,193-token request with HTTP 400. The training batch check caught the missing row before the update. The retry in each allocation failed at the same place.

Both runs saved step 528, so updates 529–554 must be replayed. The [thinking-on scan](808625-on-only-scan.json) and [mixed scan](808626-mixed-scan.json) independently checked the models and optimizer states on December 16. The [preflight](808627-preflight.json) verified the two data manifests, the step-528 checkpoint hashes, and 16,896 distinct rank updates per arm through the saved step. Both datasets include 22 training rows and four validation rows at the full length. The two failing packs have the same token and supervision fingerprint.

## Recovery criteria

Commit `9e4c133a5ee80953fb701405098aa63ae6db26b0` on `experiment/70b-thinking-resume-dec16` reserves the additional decode token for frozen packs in the extraction server. The trainer keeps 8,192 positions, the original examples and masks, 512 anchors, the original optimizer and schedule, and the same sampler and batch checks. The source archive SHA256 is `734b4dd834fd49cf78b7fb1751b3b6c0ba03651d938a84eb61ee8e029cb9250e`.

Require a full-length hidden-state check on the failed row with the pinned teacher and matching token IDs. Then verify the training job loaded step 528, processed update 555 on all 32 ranks, and saved a newer finite checkpoint. The full epoch, validation, export and paired serving checks remain separate requirements.

The restricted project store keeps the original launch records, checkpoint snapshots, rollback decisions and recovery scripts under `dspark-opb-70b-thinking-on-dec04/provenance/step528-dec16/`. Token data stays on the cluster.

## Full-length check and submission

Beverin job 808627 on `nid002484` passed the [full-length check](808627/hs-check.log). The [extraction command](808627/vllm_command.txt) requested a context of 8,193 with tensor parallelism 2 and memory utilization 0.62. All 8,192 token IDs matched. The returned tensor had shape `[8192, 6, 8192]` and finite values. The target's top prediction agreed with 7,213 of 7,978 supervised next tokens (90.4%). This checks hidden-state alignment on a single example. It gives no estimate of drafter acceptance or speedup.

Slurm [accepted job 808630](808630/sbatch-result.json) at 01:16 UTC on December 16 for the thinking-on arm. The [launch script](808630/launch.sbatch) requests 16 MI300A nodes for up to 24 hours. It matches job 800867 after substituting the new source revision. The one-time submission used the same run ID and the original training data. The mixed checkpoint remains at step 528.

The original controller treats any terminal rollback record as a hold. It can see an active allocation by name, but the one-time submission has its own [receipt](808630/intent.json). No automatic continuation was submitted. Before any later allocation, reconcile job 808630 and the latest checkpoint, deployment audit and finiteness scan. Preserve both the terminal history and the remaining rollback limits.

The December 11 attempts used 387.96 MI300A GPU-hours combined. The two December 16 scans and the full-length check used another 2.27 GPU-hours. These totals use [elapsed Slurm allocation time](recovery-accounting.psv) in UTC times allocated GPUs and exclude generation, dataset assembly and job 808630.

The [probe checksum record](808627/verified.sha256) uses original cluster paths. The restricted store retains the one-off probe and recovery commands in `provenance/step528-dec16/`, including `check-808627/preflight.py`, `check-808627/launch.sbatch`, `resume.py`, `resume-on-only.cmd` and `control/submissions/`. The original trainer admission is in `provenance/runtime-admission-777616/`. The patched Speculators revision is `7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00` with patch SHA256 `2314568c56ec7185d7b0db22926761d6e082c455dd2dbe8cfb9fa41c5026ed50`.

## Thinking-on recovery verified

Job 808630 started on Beverin at 07:13:27 UTC on December 18. The [startup record](808630/startup.json) identifies all 16 nodes and 64 GPUs. The trainer reported a mid-epoch resume from [step 528](808630/initial-training-state.json). All 16 servers used the same [extraction command](808630/vllm_command.txt) and [teacher hashes](808630/checkpoint_sha256.txt) as one another. The [training command](808630/train_command.txt) and [configuration](808630/run.yaml) kept the original training sequence length of 8,192.

The [recovery check](808630/recovery-progress.json) compared the input and supervision fingerprints and counts for steps 529–554 with job 800867. All 832 rank records matched. All 32 ranks then completed optimizer update 555 at 08:04 UTC, including rank 1 with the exact 8,192-token pack from the failed attempt. The trainer sampled 16,384 anchors on that update.

At 08:57 UTC, the trainer verified a finite checkpoint at step 792, preserving 264 updates since the resume. The [rank records through step 792](808630/rank-receipts-529-792.json) cover all 8,448 expected pairs of step and rank. All 4,325,376 sampled anchors came from thinking-on examples. This verifies recovery through the original failure. Epoch completion, validation, export and serving remain separate checks.

The [Speculators patch](808630/speculators.patch) is the trainer's original copy. Removing its first line with the repository path and restoring the final newline reproduces the deployment patch hash above.

The check through step 555 and the checkpoint marker used the verification logic in `provenance/step528-dec16/verify_progress.py` with SHA256 `719add03b45613c213e45e307496efffb0328e5d68e6fd12820c9d661ea7b6f8`. A separate [read-only command](808630/rank-receipts-529-792.sh) reproduces the rank summary through step 792. In the restricted campaign directory, `deploy` points to `training/runs/opb70b-dec04-on-only/deployments/808630/` and `proof` points to `provenance/step528-dec16/`. The original rank records stay in the deployment directory.

## Allocation outcome

The trainer stopped at its configured deadline and saved [step 6,840](808630/final-training-state.json) at 06:35:52 UTC on December 19. The [allocation summary](808630/allocation-summary.json) records a successful resume, one attempt, 6,312 saved updates and no audit errors. The scan independently verified the saved tensors and recorded hashes for the model, optimizer, [configuration](808630/checkpoint-config.json) and training state. The summary also includes the scheduler hash and the checksum of the full `job-audit.json` in the deployment directory.

The [rank summary](808630/allocation-receipts.json) covers all 201,984 optimizer records for updates 529–6,840 across 32 ranks. This includes the replay of steps 529–554. These updates consumed 772,323 thinking-on examples with 1,178,379,919 supervised tokens and zero thinking-off examples. The first 100 logged training losses averaged 0.58283 and the last 100 averaged 0.38757. These training measurements do not establish held-out quality or serving speed. The [read-only summary command](808630/allocation-receipts.sh) takes the same `deploy` directory as above.

Slurm [recorded](808630/accounting.psv) a clean exit at 06:39:02 UTC after 23 h 25 min 35 s on 64 MI300A GPUs (1,499.29 allocated GPU-hours). The observed mean interval of 12.895 seconds between completed updates includes intermediate saves. At that pace the remaining training would take about 15.8 hours, excluding queue time, startup, final validation and shutdown.

This allocation ended before epoch completion. The [rollback ledger](808630/rollback-ledger.json) retains the terminal entry for job 800867 and the clean exit for 808630. The original controller's status file predates the end of 808630. Its “training active” text is stale. No automatic continuation was queued.

## Continuation from step 6,840

After separate approval, Slurm accepted job 814888 at 18:57:49 UTC on December 19 for one allocation of 16 Beverin nodes, with a 24-hour limit. The [submission record](814888/intent.json) selects only the thinking-on arm. The [submitted script hash](814888/sbatch-argv.json) matches the [script used by 808630](808630/launch.sbatch) byte for byte. Memory settings, sequence length, batch size, optimizer, scheduler and data are unchanged.

Before submission, the [checkpoint hashes](814888/checkpoint.sha256) matched the independent scan and the recorded scheduler hash. The [preflight](814888/submit.log) checked 122 files against the archived training source, the admitted trainer, the frozen packing plan and the step-6,840 state. The [plan](814888/plan.txt) requires evidence of a mid-epoch resume, new optimizer updates, finite final validation, a matching completion marker, a successful checkpoint scan and a clean audit. The [verification hashes](814888/verified.sha256) refer to records in the restricted campaign store under `provenance/step6840-dec19/`. This directory also preserves the starting checkpoint and the one-time submission command.

## Completed training updates

The [startup record](814888/startup.json) confirms a resume from [step 6,840](814888/initial-training-state.json) on all 16 nodes. The [training command](814888/train_command.txt) and [extraction command](814888/vllm_command.txt) preserved the previous settings. All 32 ranks finished the next update at 20:55:27 UTC on December 19, and the trainer verified its [first new checkpoint](814888/step-6864-verified-finite.json) at step 6,864.

The [epoch audit](814888/epoch-receipts.json) matched the example counts and token and supervision fingerprints of **360,224 distinct step and rank pairs** to the frozen pack schedule. It checked and excluded two superseded copies of steps 529–554 from job 800867, a total of 1,664 rank records. The retained updates consumed 1,378,150 thinking-on examples, 2,842,344,666 input tokens and 2,100,317,673 supervised tokens. All 184,426,143 sampled anchors came from thinking-on examples.

| Job | Saved updates | Rank records | Mean seconds between updates |
|---|---:|---:|---:|
| 800867 | 1–528 | 16,896 | 12.8487 |
| 808630 | 529–6,840 | 201,984 | 12.8950 |
| 814888 | 6,841–11,257 | 141,344 | 12.5631 |

The final update completed at 12:20:06 UTC on December 20. The trainer verified step 11,257 at 12:21:20 UTC with both learning rates at zero. The epoch archive and checkpoint share the same model, configuration, state and verification files. All 4,417 training losses logged in 814888 were finite. The first 100 averaged 0.38638 and the last 100 averaged 0.35802. Held-out quality and serving speed require separate measurements.

To reproduce the [read-only audit](814888/epoch-receipts.sh), set `root` to the restricted `dspark-opb-70b-thinking-on-dec04` campaign directory and run `root="$root" bash epoch-receipts.sh` from the archive directory with NumPy available. Each job's digest covers the complete raw rank files in filename order, including superseded records. The intervals use the last rank to finish each endpoint and exclude inter-allocation downtime.

## Interrupted validation

Validation started at 12:21:21 UTC on December 20. The [watchdog](https://github.com/swiss-ai/apertus-speculative-decoding/blob/9e4c133a5ee80953fb701405098aa63ae6db26b0/methods/dspark/train/train-node.sh#L124-L153) watches the trainer logs for phase changes, checkpoints and training steps. It cannot see batches advancing within validation. All 16 nodes reported a stall between 16:22:15 and 16:22:16 UTC, and the process supervising rank zero sent SIGTERM at 16:23:16 UTC.

The [interruption record](814888/validation-interruption.json) shows 173,063 successful extraction requests by 16:22:06 UTC. In a ten-minute window shortly before the alarm, all 16 servers were active, with 446–468 successes per server. No HTTP error responses appeared in the sampled completion requests. The count corresponds to roughly 63% of the 274,948 held-out rows and suggests about 6.4 hours for a pass at this pace. Requests can precede batch completion, and the counters begin at the first server statistics line after validation starts. This estimate cannot establish exact coverage or a validation score.

The [built-in retry](814888/attempt-1-rollback.json) reused step 11,257 in the same Slurm allocation. The second [trainer command](814888/attempt-2-train_command.txt) differs from the first only in its timestamp. The log confirms a validation-only resume for epoch 1 at 16:28:08 UTC. Validation begins again from the start. At that point the allocation had 3 h 36 min left before its 20:04:35 UTC limit.

Run `root="$root" bash validation-interruption.sh` with the same campaign root to reproduce the [read-only check](814888/validation-interruption.sh). The byte offsets are the last complete lines observed in each extraction log before the first alarm. The raw logs remain on Beverin. [Candidate changes for a future allocation](https://github.com/swiss-ai/apertus-speculative-decoding/compare/a0d2b486526f78cd17c030a999ec11242260b070...ffa3f5966054e383affc8078c34fba37e4b493f1) report synchronized validation progress and prevent a duplicate pass on resume. Job 814888 kept its original launch code.

## Validation recovery at step 11,257

A second pass could not fit in the remaining time on 814888. After [preserving the checkpoint](814888/cancel-intent.json), the operator stopped the retry with approval. [Slurm](814888/accounting.psv) recorded cancellation at 16:36:19 UTC on December 20, after 20 h 31 min 44 s on 64 MI300A GPUs (1,313.85 GPU-hours). This allocation has no final job audit or held-out score. The [ledger](814888/rollback-ledger.json) records a recovery from the watchdog interruption and zero numerical rollbacks.

The restricted campaign store keeps all seven original files under `provenance/step11257-dec20/checkpoint-814888/` as hard links to the saved checkpoint. The [evidence manifest](814888/evidence-814888.sha256) covers 256 records from the interrupted allocation, including raw logs, per-rank receipts, the [configuration](814888/run.yaml) and the [final training state](814888/final-training-state.json). A [supplement](814888/evidence-814888-supplement.sha256) adds the 16 trainer logs from the canceled retry, 16 memory logs and 16 readiness markers. Verify these paths from the campaign root. The next scan supplies the model and optimizer hashes.

Under the [recovery plan](816012/plan.txt), Beverin ran [scan 816012](816012/accounting.psv) on one MI300A node for 92 seconds (0.10 allocated GPU-hours). The [scan](816012/finiteness-scan.json) confirmed finite model and optimizer tensors, matched the step-11,257 marker from 814888 and recorded SHA256s for the model, optimizer, scheduler, configuration and trainer state. The scan produced no optimizer updates.

Slurm [accepted job 816014](816014/sbatch-result.json) at 16:44:48 UTC. The [script](816014/launch.sbatch) requests 16 nodes for up to ten hours, with one trainer attempt and requeue disabled. The job name remains the original training name because it shares the checkpoint location. The [submission](816014/intent.json) specifies validation only and binds the job to scan 816012. Before starting the trainer it must verify the scan digest and recompute all five hashes. The trainer must load step 11,257, skip optimization and validate epoch one once. Rank zero reports synchronized progress every 50 validation batches. The final tensor check runs inside this same allocation.

The [source](https://github.com/swiss-ai/apertus-speculative-decoding/tree/63a042b8aec786ad30023c0839c4ae05b47745df/methods/dspark) is on `fix/beverin-thinking-validation-dec20`. The [one-time submitter](816012/validate-11257.py) checked all 122 files against the [archive](816012/source.sha256), the original trainer admission, the saved checkpoint and the frozen data manifest. The [submission checksums](816012/submissions.sha256) and [controller record](816014/beverin.json) cover the two accepted jobs. The validation result requires a successful Slurm exit, finite metrics, a matching completion record, an unchanged checkpoint, zero training updates and a clean validation-only audit. The paired serving comparison remains open.

## Validation completed

Beverin [job 816014](816014/accounting.psv) ran from 09:21:41 to 16:28:56 UTC on December 21. All 32 ranks on 16 nodes started from [step 11,257](816014/initial-training-state.json). The [startup check](816014/startup.json) matched the [trainer command](816014/train_command.txt), [extraction command](816014/vllm_command.txt), [teacher weights](816014/checkpoint_sha256.txt), training configuration and runtime to the previous allocation, allowing for new command timestamps. Validation ran from 10:01:47 to 16:26:49 UTC (6 h 25 min 2 s). Rank zero reported 42 synchronized progress events at 50-batch intervals through batch 2,100. The job completed in one attempt.

| Held-out metric | Value |
|---|---:|
| Loss | 0.442423 |
| Analytical token acceptance rate | 59.56% |
| Expected accepted length under rejection sampling | 4.0486 tokens per block |
| Greedy accepted length | 4.1564 tokens per block |
| Greedy token agreement | 61.22% |

Both lengths include the verifier's bonus token. [Speculators](https://github.com/vllm-project/speculators/blob/7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00/src/speculators/models/dspark/metrics.py#L145-L178) derives the first length from acceptance probabilities and the second from consecutive greedy matches. These [held-out metrics](816014/val_metrics.json) do not establish serving speedup or which training arm is better.

The [server counts](816014/validation-requests.json) show 274,951 successful completion requests and no other HTTP response codes for those requests. Three hidden-state file-lock timeouts led to retries on nodes 13, 14 and 15. The three retries match the excess of successful requests over the 274,948 held-out rows. Two connection errors on nodes 10 and 12 also recovered. The trainer reported no exhausted retries or dropped samples. These aggregate counts cannot prove each individual row was scored exactly once.

The [audit](816014/job-audit.json) recorded zero optimizer steps and no checkpoint save. The [final scan](816014/finiteness-scan.json) matched all five hashes from [scan 816012](816012/finiteness-scan.json), including the model, optimizer and scheduler. The [completion marker](816014/single-epoch-complete.json) matches the finite validation metrics in the checkpoint and epoch archive. The [final state](816014/final-training-state.json) remains at step 11,257 with epoch index 0 and local step 0. Both learning rates reached zero. No head was exported or deployed.

The validation job used **455.73 allocated MI300A GPU-hours**. Together, the three thinking-on training allocations ([800867](recovery-accounting.psv), [808630](808630/accounting.psv) and [814888](814888/accounting.psv)) and validation used 3,461.49 GPU-hours, including the failed start and interrupted validation. The two standalone thinking-on scans and full-length check bring this to **3,463.76 GPU-hours**. This accounting uses allocated GPUs times elapsed time and excludes generation, assembly, the mixed arm and queue time.

The restricted store retains the [startup files](816014/startup.sha256) in `provenance/step11257-dec20/validation-816014-start/`. The trainer's [Speculators patch](808630/speculators.patch) is byte-identical to the copy recorded for 816014. The [evidence manifest](816014/evidence-816014.sha256) covers 290 files relative to the campaign root, including original logs, the two patch formats, per-node runtime records and `provenance/step11257-dec20/validation-816014-finish/verify-816014.py`. That read-only check used Python 3.11 with the campaign root as its argument.
