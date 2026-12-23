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
