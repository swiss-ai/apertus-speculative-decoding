# Chonk draft-length matrix postprocessing

Run reduction and grading on Clariden. The source checkout must contain these scripts and the pinned recipe receipts under `results/chonk/v02-claim-score-20261129/`. Use new output paths for each attempt.

Use the completed protected allocation directories in the block arguments. Point `smoke` at the corresponding smoke allocation and `serial` at the separate rank-zero greedy allocation.

```bash
tools="$repo/experiments/chonk-rollout/long-v028"
blocks=(
  --block "round-6-r0=$first_slow"
  --block "round-6-r1=$second_slow"
  --block "round-0-r0=$round_zero"
  --block "round-2-r0=$round_two"
  --block "round-4-r0=$round_four"
)
python3 "$tools/reduce_matrix.py" --smoke "$smoke" --smoke-only "$new_smoke_summary"
sbatch "$tools/score_matrix.sbatch" "$repo" "$new_protected_grading_dir" "${blocks[@]}"
```

After the CPU job finishes, verify its `SHA256REPORT` and bind the grade counts to the timed cells.

```bash
python3 "$tools/reduce_matrix.py" --smoke "$smoke" --serial-run "$serial" \
  --grades "$new_protected_grading_dir/counts.json" "${blocks[@]}" "$new_aggregate"
python3 "$tools/report_matrix.py" "$new_aggregate" "$new_report"
python3 "$tools/plot_matrix.py" "$new_aggregate" "$new_chart"
```

The Markdown and plot can be generated from the aggregate on any machine with Python. The chart uses Matplotlib. If CPU grading or the serial validation are still running, omit their respective arguments to get a timing preview. Pass the diagnostic's allocation directory with `--prefix-run` and its protected archive with `--prefix-archive` to verify the checksum and include the full-target score check in the decision.

Keep the request rows, prompt manifest, token log probabilities, parser sources and scoring logs in protected storage. The aggregate includes measured durations and counts along with the hashes needed to match them to the original runs. The round 6 repeats share 16 prompt clusters in the paired answer analysis. The other rounds contribute 48 separate clusters. The result records the two observed slow-round gains, their range, the replication wins and pooled replication time. The fixed-work diagnostics record whether both arms observed the intended simultaneous running batch and zero preemptions.
