# Apertus 1.5 70B DSpark · thinking-on · ten epochs

## First submission

Beverin [accepted job 818837](818837/accepted.txt) at 15:19:04 UTC on December 22, 2026. The submission snapshot was pending priority. Its start and end times were scheduler estimates. The [one-shot receipt](818837/sbatch-result.json) covers one six-hour allocation of 16 MI300A nodes, four GPUs per node. Slurm requeue is disabled. The launcher submitted no successor.

The [Slurm script](818837/launch.sbatch) matches the script retrieved from Slurm by job ID and the digest in the [submission arguments](818837/sbatch-argv.json). It requests a fresh start with a planned stop at **update 640 of 112,570**. The ten-epoch learning rate peaks at 0.0003 after 1,125 updates. The first stop should save both rates at about 0.000170667. The [plan](../../../../experiments/train-70b/dspark-thinking-on-10ep-20261219/README.md) describes the validation and restart criteria.

The separate [one-epoch baseline](https://github.com/swiss-ai/apertus-speculative-decoding/tree/87f8d2746251485cfcf27a16ffdadfec3b387b1c/results/70b/dspark/thinking-data-20261204/recovery#validation-completed) remains at step 11,257. The mixed arm has its own run directory. This launch reads only the thinking-on partition of [assembly 4148251](../thinking-data-20261204/recovery/4148251-comparison.json).

## Reproducibility

- The [launch revision](https://github.com/swiss-ai/apertus-speculative-decoding/tree/bc8443ca75d230a8c2a07577ffa867f9802ada29/methods/dspark/train/thinking-on) and [branch](818837/BRANCH) identify the deployed code. [Source checks](818837/source.json) bind the trainer checkout and patch to the [payload manifest](818837/PAYLOAD.sha256), which includes the schedule, scripts and revision.
- The [archive and input digests](818837/inputs.sha256), [dataset manifest](818837/dataset-manifest.json) and [environment](818837/environment.toml) identify the protected inputs. The [submission manifest](818837/manifest.sha256) can be verified with `sha256sum -c manifest.sha256` inside `818837`.
- Under `/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04/ten-epoch-dec22` the project store holds the source archive in `provenance` and the new run in `training/runs/opb70b-on-10ep-dec22`. Checkpoints, full logs and per-rank optimizer receipts remain there. Restricted inputs stay on the cluster.
- Before any production updates, the [in-job checks](../../../../methods/dspark/train/thinking-on/admit-ten.sh) require matching teacher files on every node, the pinned trainer's synthetic restart test and a separate hidden-state request for pack 17,729. The expected returned shape is 8,192 × 6 × 8,192 with finite values and identical token IDs.
- After the first stop, check the [independent scan](../../../../methods/dspark/beverin/scan_checkpoint.py), [receipt audit](../../../../methods/dspark/train/thinking-on/pilot_receipts.py), saved step and actual learning rates. A full 640-update segment produces 20,480 unique update/rank pairs. The next allocation needs separate approval.
