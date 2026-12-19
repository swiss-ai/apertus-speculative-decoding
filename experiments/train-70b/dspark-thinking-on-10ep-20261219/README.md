# Apertus 1.5 70B DSpark thinking-on · ten-epoch plan

**Proposed, awaiting launch approval.** Start a new drafter from step zero and train it for **112,570 updates**. Give the run its own ID, checkpoint directory, accounting and export path. Keep the one-epoch experiment and its job [814888](../../../results/70b/dspark/thinking-data-20261204/recovery/814888/intent.json) independent. The mixed arm stays untouched. Only launch explicitly approved jobs. Further allocations and any cancellations require approval.

The question is whether ten passes over the thinking-on corpus improve held-out drafting and paired serving performance. Keep the one-epoch head as an external baseline. Within this run, compare the saved heads from epochs 1, 5 and 10 to measure progress under the same schedule. The separate one-epoch run used a different peak learning rate and decay horizon.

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

The [current 70B run](../../../results/70b/dspark/thinking-data-20261204/recovery/808630/run.yaml) warms up over 112 updates and exhausts its learning rate at step 11,257. Its saved [step-6,840 rate](../../../results/70b/dspark/thinking-data-20261204/recovery/808630/finiteness-scan.json) is 0.000237793. The proposed schedule would have reached 0.000284616 at that point. Starting fresh preserves the intended trajectory and avoids a jump after the first epoch.

## Data, model and checks before launch

- Reuse only the thinking-on arm from [assembly 4148251](../../../results/70b/dspark/thinking-data-20261204/recovery/4148251-comparison.json). Each epoch covers 1,378,150 examples and 2,100,317,673 supervised tokens. Keep all 274,948 validation rows separate. Verify the dataset manifest, held-out split, teacher revision and pack hashes against [schedule.json](schedule.json).
- Use 16 MI300A nodes, two TP2 extraction GPUs and two FSDP training ranks per node. Retain 8,193 extraction positions for 8,192 input tokens and the extra decode token. Keep the five-layer head, target layers 1/20/39/58/77, block size 8, Markov rank 256, confidence head, eager loss with CE 0.1 and TV 0.9, Muon and AdamW, and seed 42. Preserve the [recorded environment](../../../results/70b/dspark/thinking-data-20261204/recovery/808630/environment.toml) and [trainer patch](../../../results/70b/dspark/thinking-data-20261204/recovery/808630/speculators.patch).
- Add a dedicated multi-epoch launch path. The current [campaign](../../../methods/dspark/train/thinking-on/campaign.sh) fixes one epoch. The [sampler](../../../methods/dspark/train/thinking-on/pack_runtime.py) refuses epoch index 1 and uses the global step to address a single epoch. Preserve the existing one-epoch path. Reuse the [multi-epoch checkpoint handling](../../../methods/dspark/beverin/multi_epoch.py) and adapt the guard, audit and export checks to ten validated epochs, including validation interrupted at a time limit.
- Shuffle whole frozen packs deterministically each epoch. For zero-based epoch `e`, apply PCG64 with seed `0 + e` to the 360,224 base pack IDs and reshape to 11,257 updates by 32 ranks. Hash the row-major little-endian uint32 array. Use the same pack ID for loading, batch verification, anchor accounting and audit. Retain the global step in each receipt. For one-based update `u`, use `divmod(u - 1, 11257)` for the epoch and local row. Replay only the unfinished suffix after a resume.
- Before production, test the changed sampler with the pinned trainer on a small synthetic corpus. Verify an interrupted mid-epoch resume and an epoch boundary, including learning rate, optimizer state, pack order, incomplete validation recovery, finite tensors and rank receipts. Rebind the [runtime smoke check](../../../methods/dspark/train/thinking-on/smoke_binding.py) to the tested code. The earlier one-epoch admission cannot certify a changed sampler.
- Before production, independently replay the [previously failing 8,192-token pack](../../../results/70b/dspark/thinking-data-20261204/recovery/808630/recovery-progress.json) with the new runtime. Require the original fingerprint, exact token IDs and finite hidden states. The proposed permutation places base pack 17,729 at update 9,304 on rank 27, about 33 training hours in. Check that receipt again when training reaches it.
- For the first full-layout pilot, start fresh and use the [segment stop](../../../methods/dspark/beverin/train_hooks.py) at update 640 (about 2.3 training hours). Keep the full 112,570-update schedule. Verify the finite checkpoint and all 20,480 rank receipts, then check that the first approved resume loads step 640, uses the saved rate and completes update 641 on all ranks. Keep checkpoint frequency 1/128 epoch, the existing numerical and rollback guards, the 40-minute shutdown margin, independent scans at allocation end and per-epoch archives.

## Completion and cost

Require 3,602,240 unique global-step/rank pairs, matching pack fingerprints, 13,781,500 example presentations, 21,003,176,730 supervised-token presentations and zero thinking-off examples. Count repeated receipts once and reject inconsistent replays. Require ten finite held-out evaluations, the final state at epoch index 9 with local step 0 and global step 112,570, an independent final scan and a verified source-to-export weight mapping.

Evaluate epochs 1, 5 and 10 on the same held-out requests, target revision, draft lengths and loads. Measure correctness, acceptance, latency and throughput against the same target-only control. A lower training loss alone cannot justify deployment. Keep the current head unless correctness passes and paired serving shows an improvement at the intended operating point. Record regressions and uncertainty.

At [12.895 seconds per update](../../../results/70b/dspark/thinking-data-20261204/recovery/808630/allocation-receipts.json), training projects to **403.2 hours** or **25,806 allocated GPU-hours** across 64 GPUs. The short pilot leaves 111,930 updates, about 400.9 hours. Allowing 23 h 20 min of training per subsequent allocation gives a lower bound of **19 training allocations including the pilot** at this pace. Queue delays, startup, validation, failed attempts, scans and export add time. No resources are reserved by this plan.

## Reproduce the schedule

Run `python schedule.py | diff -u schedule.json -` in this directory with NumPy (checked with 2.5.4). The [calculator](schedule.py) checks the archived assembly digest and ten distinct full permutations using only integer pack IDs. It does not read training examples, implement the trainer changes or submit jobs.
