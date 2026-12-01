# Apertus 1.5 70B DSpark epoch 10

The ten-epoch thinking-off run `opb-thinkoff-16n-alps-10epoch-20261107T134658Z`
used **24,191 allocated GPU-hours** on Beverin. The total covers every
allocation attached to this run, including failures, interruptions and
resumes. The accounting scope excludes the earlier one- and two-epoch runs,
corpus generation, export and serving.

## Training accounting

The [job ledger](dspark-70b-training-accounting.csv) joins the 46 numeric
directories under the run's `deployments/` to allocation-level Beverin
`sacct` records by job ID. It uses `AllocTRES` entry `gres/gpu` multiplied
by `ElapsedRaw` in seconds, including all 64 GPUs per allocation for
training and hidden-state extraction. The ledger records the local Slurm
timestamps (CET, UTC+01:00).

| Slurm state | Jobs | GPU-seconds |
|---|---:|---:|
| Completed | 11 | 54,741,184 |
| Failed | 25 | 677,504 |
| Node failure | 4 | 9,505,344 |
| Timeout | 4 | 22,121,920 |
| Cancelled | 2 | 41,152 |
| **Total** | **46** | **87,087,104** |

Dividing the unrounded total by 3,600 gives 24,190.862222 GPU-hours.
Exact-name accounting also shows job `768427` cancelled before start, with
zero allocated GPUs and zero elapsed seconds. It has no deployment directory.

Run the following on Beverin to retrieve the records and deployment IDs.

```bash
run=opb-thinkoff-16n-alps-10epoch-20261107T134658Z
work=/iopsstor/scratch/cscs/faruk_zahiragic/beverin-feasibility/runs
find "$work/$run/deployments" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort -n
SLURM_TIME_FORMAT=standard sacct --allocations --parsable2 \
  --starttime=2026-11-07 --endtime=2026-12-02 --name="dspark-70b-$run" \
  --format=JobIDRaw,JobName%100,State%30,ElapsedRaw,AllocTRES%100,AllocNodes,Start,End,ExitCode
```

## Checkpoint access

CSCS team members with `infra01` project access can read the verified export
from the project store. This copy contains the two inference files and the
original export package's training and export provenance.

```bash
cd /capstor/store/cscs/swissai/infra01/speculative-decoding/DSpark_Apertus_1.5_70B/dspark_apertus15-70b_open-perfectblend_thinking-off_epoch10
sha256sum --check --strict checkpoint_sha256.txt
```

The project-store copy was verified in the CPU transfer allocation `4083322`.
The export was produced by Clariden job `4078996` from the zero-based
`checkpoints/epochs/epoch-9` at global step 81,795. Beverin job `767699`
trained the last step and job `768426` ran the final validation.
[Original export and run provenance](https://github.com/swiss-ai/apertus-speculative-decoding/tree/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/task-speed/export-e10)

| File | Bytes | SHA-256 |
|---|---:|---|
| `config.json` | 2,224 | `962fe2e28df9cfc38b4f1947c3cf8eb5eb18341cb1d0ad65084b41511bd3ffeb` |
| `model.safetensors` | 12,954,592,826 | `a7ce255505d6fe976212f5ea4189ebc61c0bf28ef3598357c5dfb23afb01e04e` |

The [release provenance](../../release/dspark/70b-off/PROVENANCE.md) links the
configuration, runtime overlays and benchmark artifacts.

The original request records, metric snapshots and captures are retained in
`/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/70b-task-speed/dspark-10ep-task-speed-20261201-raw.tar.gz`.
[Raw archive checksum](https://github.com/swiss-ai/apertus-speculative-decoding/blob/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/task-speed/dspark-10ep-task-speed-20261201-raw.tar.gz.sha256)
