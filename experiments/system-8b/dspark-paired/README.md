# Apertus 1.5 8B DSpark paired TP1 qualification

Test whether the two frozen epoch-10 DSpark heads accelerate plain Apertus 1.5 8B serving at TP1, and whether publishing the thinking-off specialist adds value over the thinking-on head. Expect the matching head to accept more draft tokens in its trained mode. Both heads run in both native request modes. The additional-head threshold is at least 10% more throughput than the thinking-on head on confirmed thinking-off traffic at a declared load, with a deployment-level interval excluding parity and acceptable latency and correctness.

The runtime and both checkpoints match the December 1 release qualification. Image, target, weights, runtime overlays and source patches are pinned in [runtime.json](runtime.json). The server uses the target snapshot's native chat template and inspects token IDs from two real completions on each smoke deployment. Each arm must render the `Deliberation` switch, return a completed answer in both modes, and emit a nonempty native reasoning span on the thinking-on request. DSpark arms must also accept draft tokens. No measurement job is eligible until the smoke has passed.

Prepare and submit from an isolated checkout on Clariden. Use a new, private campaign directory in shared project storage. A failed attempt stays in its own directory.

```bash
RUNNER=experiments/system-8b/dspark-paired
python3 "$RUNNER/run.py" "$CAMPAIGN" "$CAMPAIGN" prepare
mkdir -m 700 "$CAMPAIGN/smoke"
sbatch --parsable --account=infra01 --partition=debug --time=01:30:00 \
  --job-name=paired8b-smoke --output="$CAMPAIGN/smoke/job.out" \
  "$RUNNER/run.sbatch" "$PWD" "$(git rev-parse HEAD)" "$CAMPAIGN" "$CAMPAIGN/smoke" smoke
```

The system node provides four GH200 GPUs. The runner exposes only one GPU to each server. All arms within a comparison run sequentially on the same physical GPU. The GPU slot rotates by deployment block. Raw completions and prompts remain on Clariden.

The common benchmark pins the six frozen task-speed slices. Stage the frozen corpus (including the reference arguments and manifest) in `$CAMPAIGN/corpus`. Use `submit-blocks.sh` after the native smoke passes. The two screen blocks compare five fresh deployments at concurrency 1 and 32 with the first eight prompts from each slice. Calculate the per-head, per-mode, per-concurrency selection from the screen; retain `k=3` within 5% of the faster setting. Use the observed cell durations to set the confirmation partition count and job walltime. Each partition reruns its applicable plain and speculative configurations on its own same-GPU allocation. Run confirmation on the five fresh blocks, the remaining 24 prompts, and the frozen selection. Each confirmation block includes sampled math and code, and the required `k=3` high-load comparisons.

```bash
"$RUNNER/submit-blocks.sh" "$CAMPAIGN" screen initial 1 "$SCREEN_MINUTES"
PYTHONPATH=src python3 -m apertus_bench.dspark_paired select --size 8b \
  --root "$CAMPAIGN/screen/initial" --out "$CAMPAIGN/selection.json"
PYTHONPATH=src python3 -m apertus_bench.dspark_paired project --size 8b \
  --root "$CAMPAIGN/screen/initial" --selection "$CAMPAIGN/selection.json" \
  --out "$CAMPAIGN/projection.json"
"$RUNNER/submit-blocks.sh" "$CAMPAIGN" confirm initial "$PARTITIONS" "$CONFIRM_MINUTES" \
  "$CAMPAIGN/selection.json"
```

Each partition has a dedicated plain restart on the allocated GPU before measurement. It and every measured deployment run two greedy captures per mode on the first screen prompt from each slice, with a 384-token cap. The two baseline pairs use the same request seeds. The report calibrates both candidate repeats against the within-deployment and cross-restart variations of plain, using the project's declared margins. Timing cells and correctness gate outcomes are independently retained. A failed correctness gate blocks a release recommendation for that arm and mode.

`supervise.sh` can follow a submitted smoke from a persistent Clariden shell. It submits the screen only after Slurm and the native mode check succeed. It then freezes the selected draft lengths, projects the partition count from the screen, and submits the five confirmation blocks. Its controller directory keeps the Slurm accounting, selection, projection and quantitative report. Use direct submission in place of the supervisor when recovering a failed attempt.

Slurm preemption terminates these allocations because the launcher sets `--no-requeue`. After confirming an interrupted job is terminal, invoke `recover.py` with its job ID. It submits the same full logical block or partition from the original pinned checkout into a fresh directory. It preserves the interrupted attempt and refuses to submit a duplicate. Once the replacement completes, assemble an analysis view on project storage. It contains one complete successful attempt per block or partition and an accounting receipt for every attempt.

```bash
python3 "$RUNNER/recover.py" "$CAMPAIGN" screen submit "$INTERRUPTED_JOB_ID"
python3 "$RUNNER/recover.py" "$CAMPAIGN" screen view "$CAMPAIGN/controller-recovery/screen"
```

Pass the recovered view to `select` and `project`, then resume confirmation using the original pinned launcher and the newly frozen selection. For interrupted confirmation, use `confirm` in the recovery commands and pass the recovered view to `report` with the original selection.

`follow-recovery.sh` follows an interrupted screen from a persistent Clariden shell. It waits for the original controller to finish its accounting, follows any accepted replacement, and retries a confirmed preemption once on the normal partition. When the recovered screen is complete, it selects draft lengths, launches confirmation from the original benchmark checkout, and verifies the final archive. Other terminal failures stop the controller for inspection.

After the jobs reach terminal states, `archive.py --raw "$CAMPAIGN" --out "$SHAREABLE"` builds a shareable mirror. It preserves original cell summaries and metadata, and gzip-compresses sanitized request rows and metric samples. `archive-receipt.json` records the cluster source, runtime and corpus manifests, launch receipts, and fresh Slurm accounting including failed attempts. `SHAREABLE-SHA256SUMS` verifies the mirror. The original stage checksum manifests identify the full cluster artifacts.
