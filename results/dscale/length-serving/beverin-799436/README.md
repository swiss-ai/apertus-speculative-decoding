# Qwen3 DFlash step-cost diagnostics on MI300A

Job 799436 completed 2,052 cells on eager vLLM V2 `0.26.0+apertus1p5.rocm`.
For each target and workload, uniform allocation and D-cut covered active
counts 1 through 8, all 16 integer budget widths, and two passes. A bounded
archive DScale smoke added two GSM8K C8 width-eight cells per target.
The target executed exactly the requested positions in the steady steps and
DFlash still proposed all 15 drafts per active request. [Measured cells](diagnostic-costs.jsonl)

The run used fixed development prompts and forced generation to 64 tokens.
At C8 the following values are medians of the two per-pass median wall times in
milliseconds. Phase instrumentation was active, including synchronization for
controller feature transfers. The stored rows include host and GPU phase
measurements, executed positions, and ragged-step counts.

| Target | Workload | D-cut width 1 | Width 8 | Width 16 |
|---|---|---:|---:|---:|
| Qwen3-4B | GSM8K | 25.90 | 30.64 | 31.17 |
| Qwen3-4B | HumanEval | 25.72 | 30.49 | 31.32 |
| Qwen3-8B | GSM8K | 26.86 | 31.91 | 33.12 |
| Qwen3-8B | HumanEval | 26.74 | 31.84 | 34.25 |

The shape and timing diagnostics apply to an eager build with a forced early
horizon. The same build failed greedy fidelity before EOS on both models. The
fresh-controller profile uses the frozen candidate and natural stopping in a
separate allocation. [4B fidelity](../beverin-799358-4b/README.md) · [8B fidelity](../beverin-799358/README.md)

Slurm allocated four GPUs for 1,892 seconds, or 2.1022 allocated GPU-hours.
The two timed steps bound one GPU each for a total of 0.4761 GPU-hours.
[Accounting](accounting.psv) · [Provenance](provenance.json)
