# Thinking-disabled tool use on Apertus 1.5 8B

We expect little benefit from a second epoch-10 drafter. Short structured calls
could change this. Test plain twice and both training modes at k=3 and k=7 on
one GH200 per server with BF16, TP1 and thinking explicitly disabled. Keep
each paired block on one GPU. Use the December paired manifest (d0d41af),
the updated template and final PR 22 parsers. Run the earlier parsers on
plain separately. Supplementary probes never enter BFCL scores.

Screen on two reversed blocks of independent synthetic tool tasks. Pick each
head's k by C32 correct calls/s, preferring k=3 within 5% of the faster rate.
Freeze selections and pilot projections before eight independently restarted
blocks on all 2,501 BFCL single-turn reference tasks at C1 and C32. Include
failures in elapsed time. Only complete checker-passing call sets earn credit.
Compare matched and independently selected lengths. Separately evaluate all
4,441 BFCL v3 cases at both loads on all six deployments (0.001 requested,
0.01 effective). Group related scenarios in paired stratified resampling.

Require a selected C32 specialist gain of at least 10% with the two-sided 95%
interval excluding parity. Require one-sided 95% accuracy bounds above −2 pp
versus both plain and competitor, at most 10% p95 TTFT, TPOT and E2E
regression, ≥99% transport, full token accounting, valid counters and the
paired calibrated greedy gate including a restarted plain control. Hold for
unexplained correctness failures. Favor one general head only if it passes
and the specialist's upper bound is below 10%. Otherwise report inconclusive.

Prioritize ongoing speculative decoding research. Check Slurm before submitting,
use reduced job priority and fresh attempt paths. Keep all decoded captures,
logs, BFCL inputs and tool results on Clariden. No model or Slack publication.

## Private runtime inputs

Use the upstream repositories and hashes in pins.json. Download
`chat_templates/Apertus_1p5/chat_template.jinja` from swiss-ai/apertus-omni-tokenizer.
Fetch the two parser files from swiss-ai/vllm under `vllm/reasoning` and
`vllm/tool_parsers`, and the old pair from the tokenizer repository under
`parsers/vllm` with the filename prefix `old_`. Place those files under
`$root/sources` alongside swiss-ai/evals-post-train's `scripts/custom/bfcl.py`,
`requirements/bfcl-runtime.lock` and the PyPI bfcl-eval 2026.3.23 wheel named
`bfcl.whl`. Keep the directory private. The runtime copies only the pinned
DSpark overlays and patches from the sibling December 2 archive. Bind mounts
replace the parser modules. Only two import paths change for the July image.

Build the offline CPU evaluator on a connected machine. The campaign used
Astral's stripped aarch64 GNU CPython 3.11.16 build 20260901, archive digest
`f9308ed57184fae73941c712ed847be420ce36d31ba73ce53f0508a1ee752f68`.
Extract to `python/`, then from the parent directory run

```bash
uv pip install --target site --no-deps --python-version 3.11 \
  --python-platform aarch64-manylinux_2_35 --require-hashes \
  --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  -r sources/bfcl-runtime.lock
unzip -q sources/bfcl.whl -d site
cp sources/bfcl.py .
tar -czf bfcl-arm.tgz python site bfcl.py
sha256sum bfcl-arm.tgz > bfcl-arm.sha256
```

Use the same verified bundle on every node. The evaluator invokes the pinned
driver with the OpenAI SDK and keeps its generation, tool simulation and scoring
intact. It traces individual HTTP attempts and simulated execution separately.
Official v3 averages the three group columns of that driver. Relevance and
irrelevance are evaluated and reported separately from the groups in this version.
The timing client uses the package's function schema conversion, language hints
and single-entry AST checker. Ground truths align by position as in the runner.

## Execution

Use one clean sparse checkout per pinned Git revision with `src`, this
directory and its sibling `dspark-paired`. From the checkout root, set
`root` to the private campaign path on project storage and use

```bash
here=experiments/system-8b/dspark-tools
"$here/submit.sh" "$root" smoke01 smoke debug 25
"$here/submit.sh" "$root" pilot01 screen debug 75 1,2 smoke01
python3 "$here/select_lengths.py" "$root/pilot01/selection.json" "$root"/pilot01/current/block-{1,2}
"$here/submit.sh" "$root" eval01 official "$partition" "$eval_minutes" 1,2,3,4 pilot01
for block in {1..8}; do
    "$here/submit.sh" "$root" "confirm0$block" confirm "$partition" "$block_minutes" "$block" pilot01
done
```

Inspect the queue, job output, server logs, probes, counters and completion
receipts before advancing. Choose partitions and durations based on current
availability, actual startup and pilot durations. The projection scales
measured time separately from fixed deployment costs. It allows 1–2× for
longer generations and 4–12 HTTP requests per multi-turn case. These are
planning assumptions. Report allocated hours from Slurm including failures.

Each official lane gets every fourth ID in each category at C1 and C32.
The same GPU handles that subset for both plain launches and all four
drafter settings. The driver's limited-run mode is used only to provide
the ID file. Its partial score files are diagnostic. Verify each ID exactly
once, restore original order, run the full official evaluator and aggregate
the merged results. Preserve the settings, traces and partial records.
Only the merged scores count. For the distinct greedy measurements, use
a 512-token limit and shuffle all 2,501 tasks once per block. Keep request
order and seeds fixed within each block. Use eight distinct Slurm allocations.
Split the shuffled list over four GPUs (625 or 626 tasks each), retaining all
six deployments per GPU. Pool credits and measured GPU-seconds within each
allocation, and resample or compare only at the allocation level for speed.
Rotate and reverse launch order to balance effects of sharing a node. Two native-token captures per
deployment and load on the first 32 prompts precede warm-up. TTFT starts
at the first content, reasoning or structured call delta visible to the
client. Time to a correct call uses the completion of the entire request.
All errors and truncated calls stay in the wall-time denominator.

## Rebuild the comparison

After verifying each export against its SHA256SUMS and unpacking into an
empty local directory, set `data` to that directory. With the repository
analysis dependencies installed, run the following using the actual
successful attempt names in block order.

```bash
python "$here/report.py" "$data/report.json" "$data/pilot01/selection.json" \
    "$data/pilot01/current" "$data/eval01/current" "$data"/confirm0{1..8}/current
MPLBACKEND=Agg python "$here/publish.py" "$data/report.json"
```

The pilot archive is created before selection. Keep the subsequently frozen
selection alongside it. Compare that record against the copy from every later
allocation. The analysis checks the pilot summary hashes, selected lengths,
measurement revision, checkpoint, deployment and pairing records. The second
command writes local tables and a chart. Neither command posts results.
