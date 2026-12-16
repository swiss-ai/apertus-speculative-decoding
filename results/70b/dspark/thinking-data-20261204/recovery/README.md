# Apertus 1.5 70B DSpark training recovery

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
