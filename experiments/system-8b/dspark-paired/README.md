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
