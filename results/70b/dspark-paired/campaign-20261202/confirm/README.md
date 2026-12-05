# Apertus 1.5 70B DSpark confirmation

Keep the epoch-10 thinking-off-trained head as the reference for the matched-training experiment. Both thinking-on settings cleared the throughput and reasoning-tail latency thresholds. Both failed calibrated greedy correctness, and the sampled GSM8K result at concurrency 1 also triggered quality review. The confirmation supports measuring future heads against this reference. It provides no release recommendation for the tested head.

## Greedy math and code

Each block pairs a separately launched plain engine and the epoch-10 DSpark head on the same dedicated four-GH200 node, with tensor parallelism 4. Five new blocks use the 24 held-out prompts per slice left after screening. The native template controls thinking mode per request. The frozen screen choices are k=7 at concurrency 1 and k=3 at concurrency 32 in both modes. The two screen blocks contribute zero observations to the confirmation intervals. [Frozen decisions](https://github.com/swiss-ai/apertus-speculative-decoding/blob/f2676ac094d93ffe79be7ee346b5f3ad358d614e/docs/dspark-paired-decisions.md) · [Screen results](../screen/README.md)

| Native mode | Concurrency | k | Plain → DSpark output tok/s | Median speedup [95% interval] | Worst median p95 TTFT / TPOT ratio | Greedy gate |
|---|---:|---:|---:|---:|---:|---|
| Thinking on | 1 | 7 | 70.04 → 334.83 | 4.769× [4.711, 4.808] | 1.093× / 0.256× | Failed in block 4 |
| Thinking on | 32 | 3 | 1,203.68 → 2,835.58 | 2.342× [2.289, 2.383] | 1.082× / 0.522× | Failed in blocks 1 and 3 |
| Thinking off | 1 | 7 | 70.09 → 354.11 | 5.053× [5.003, 5.206] | 1.138× / 0.218× | Failed in block 3 |
| Thinking off | 32 | 3 | 793.60 → 2,114.60 | 2.560× [2.429, 2.724] | 1.025× / 0.482× | Failed in block 5 |

Each block effect is the geometric mean of the two within-block throughput ratios for greedy GSM8K and HumanEval. The estimate is the median of the five effects. The 95% percentile interval enumerates all 3,125 five-block resamples. The absolute rates are reported as the median across blocks of each arm's two-slice geometric mean. The two latency columns show the worse of the two slice-specific medians of the paired p95 ratios. TTFT is time to first token, and TPOT is time per output token. The thinking-on rule requires at least 1.10× throughput, a lower interval bound above 1.00×, both latency ratios ≤1.10× on each slice, and calibrated greedy correctness for all required deployments. [Per-block effects, slice latency and verdicts](decisions.json) · [Per-cell aggregate measurements](archive/campaign/confirmation-report.json)

![Paired greedy output throughput relative to plain across five 70B deployments](dspark-70b-confirmation.png)

| Native mode | Concurrency | GSM8K speedup | HumanEval speedup | Multi-turn | Chat | Summarization | German |
|---|---:|---:|---:|---:|---:|---:|---:|
| Thinking on | 1 | 4.238× | 5.367× | 3.121× | 2.269× | 2.522× | 1.616× |
| Thinking on | 32 | 2.505× | 2.176× | 2.170× | 1.878× | 1.642× | 1.584× |
| Thinking off | 1 | 5.076× | 5.054× | 2.883× | 2.163× | 1.652× | 1.400× |
| Thinking off | 32 | 2.954× | 2.391× | 2.203× | 1.420× | 1.168× | 1.220× |

These are medians of five paired cell ratios for each slice. Thinking-on German at C=1 had 1.129× p95 TTFT and thinking-on chat at C=32 had 1.122× p95 TPOT. The two ratios are outside the 1.10× latency cap used for reasoning, which limits any inference about general traffic. [Full slice measurements](archive/campaign/confirmation-report.json)

Thinking-on GSM8K accepted fewer draft tokens per proposal than thinking-off GSM8K at both loads, dropping from 5.18 to 4.05 at C=1 and from 2.61 to 2.32 at C=32. HumanEval went the other way, from 5.33 to 6.04 at C=1 and from 2.69 to 2.80 at C=32. For GSM8K at k=7 the median seventh-slot acceptance fell from 56.2% to 34.5%, while HumanEval rose from 58.2% to 70.8%. Neither reasoning workload queued or preempted at C=1 or 32, and measured KV use stayed below 7%. The acceptance and throughput data show a slice-specific mode effect. They do not identify low acceptance as the cause of the release failure or isolate training data as a cause. [Per-position acceptance and server counters](archive/campaign/confirmation-report.json)

## Calibration and sampled quality

The calibration compares two greedy captures per arm against the plain engine and an independent plain restart on the same node. Required margins beyond normal plain variation are 0.05 for worst common-prefix fraction and normalized edit distance and two completion tokens. On thinking-on k=7 in block 4, the worst common-prefix fraction was 0.0478 against a 0.1627 floor and normalized edit distance was 0.6202 against a 0.6109 ceiling. On thinking-on k=3, block 1 had normalized edit distance of 0.6871 against a 0.6543 ceiling, and block 3 had a five-token completion-length difference against an allowance of three. Both captures failed in all three cases. Five of 20 deployment × mode gates failed across both modes. The smoke calibration covers six probes and bounds observed divergence. [Calibration protocol](archive/campaign/correctness-protocol.yaml) · [Per-block calibration records](archive/campaign/confirm)

Sampled quality uses temperature 0.7, top-p 0.8, top-k 20 and three matched seeds. Delimiters and the natural EOS determine final-answer completion. The table gives the median of within-block changes in percentage points for each thinking-on seed. A decrease of at least five points in any matched accuracy or completion comparison triggers review.

| Concurrency | Seed | GSM8K accuracy Δ | GSM8K final completion Δ | GSM8K truncation Δ | HumanEval final completion / truncation Δ |
|---:|---:|---:|---:|---:|---:|
| 1 | 11 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 |
| 1 | 29 | **−8.33** | −4.17 | +4.17 | 0.00 / 0.00 |
| 1 | 47 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 |
| 32 | 11 | +4.17 | +2.78 | −2.78 | 0.00 / 0.00 |
| 32 | 29 | −2.78 | −2.78 | +2.78 | 0.00 / 0.00 |
| 32 | 47 | −1.39 | 0.00 | 0.00 | 0.00 / 0.00 |

For thinking-on at C=1 and seed 29, median GSM8K accuracy was 91.67% on plain and 83.33% on DSpark. At C=32 the lowest matched change among the thinking-on GSM8K seeds was −2.78 points for both accuracy and completion. For thinking-off the largest decline was 1.39 points at C=32. HumanEval completion counts emitted final answers and the benchmark does not execute test cases. The same prompts were repeated across deployments and matched seeds, so the experiment estimates deployment variability on these workloads. It has limited coverage of general prompt populations and sampled answer distributions. [Matched quality by seed and block](archive/campaign/confirmation-report.json)

## Capacity check at C=128

Fixed k=3 with greedy decoding. The five-block cell medians are descriptive capacity measurements outside the selected-k operating-point decision.

| Native mode | Slice | Plain → DSpark output tok/s | Speedup | p95 TTFT / TPOT ratio | Peak waiting plain → DSpark | Peak KV use plain → DSpark |
|---|---|---:|---:|---:|---:|---:|
| Thinking on | GSM8K | 3,081 → 5,255 | 1.706× | 1.007× / 0.869× | 0 → 0 | 20.7% → 24.9% |
| Thinking on | Chat | 2,466 → 2,814 | 1.136× | 1.101× / 1.190× | 63 → 48 | 27.2% → 32.0% |
| Thinking off | GSM8K | 1,738 → 4,033 | 2.320× | 1.013× / 0.829× | 0 → 0 | 8.7% → 10.8% |
| Thinking off | Chat | 2,561 → 2,540 | 0.994× | 1.004× / 1.156× | 50 → 55 | 27.3% → 31.3% |

Both arms reached 128 running requests on every block in both slices. Chat queued on both arms and had worse p95 TPOT with DSpark in both modes. Slurm preemptions apply to earlier screen jobs. The serving engines recorded zero vLLM preemptions in these capacity cells. [Capacity metrics by deployment](archive/campaign/confirmation-report.json)

## Accounting and reproducibility

The five confirmation jobs completed 520 timed cells, 260 plain/DSpark pairs and 33,600 timed requests across 52 load shapes. No timed cell or request failed. The campaign used 89.531 allocated GH200-hours, including failures and preemptions. The live serving allocations ended after collection.

| Stage | Job IDs | Slurm status | Allocated GPU-hours |
|---|---|---|---:|
| Native smoke | 4088643 | Failed during speculative startup | 1.070 |
| Native smoke retry | 4088841 | Completed | 1.480 |
| Original screen | 4089101, 4089103 | Preempted during startup, zero timed cells | 0.386 |
| Replacement screen | 4097099, 4097100 | Completed, 144 timed cells | 12.796 |
| Confirmation | 4103990–4103994 | Completed, 104 timed cells each | 73.800 |

GPU-hours use allocated GPUs × elapsed seconds, converted to hours and rounded per row. The original controller computed the aggregate report and archived the exact source tarballs, logs, restricted captures, corpus and per-cell metrics in CAPSTOR. The receipt and raw file manifest identify those preserved bytes. The repository contains an allowlisted subset of the separate shareable archive. [Slurm accounting](archive/slurm-accounting.json) · [CAPSTOR receipt](archive/raw-archive-receipt.json) · [Raw checksums](archive/raw-archive-sha256.json) · [Shareable checksums](archive/archive-sha256.json)

The serving and per-cell reduction commit is `58a2be4eaa782851d94614b8648539ab776c64fc`. The associated `code-58a2be4ea.tar.gz` SHA-256 is `812fc4f6bf0d4c26fb4c46b4911d4a357ac7f6e1f81bc6d59be5ea09a838667b`. The target is `swiss-ai/Apertus-v1.5-70B` at `aeba489e0809b4d72f8fc69701af66cd545f7ec3`. The DSpark export is the tenth epoch (`epochs/epoch-9`, global step 81795) with SHA-256 `b3107c84eb21490e4435bac198dedce545ae026b9738da6238dede9652c7a297`. The native-chat template SHA-256 is `d23af2850029e9df88bb017e06e0c14a0462604588f1dbe4f519cdfac3e260e0`, and the squashfs container SHA-256 is `f5fc017ff794fa8d80b73dd9a788028a1872dbfc2e21c0de043fb7738c11a0b5`. The six-slice corpus SHA-256 is `31d85972fe923b464c846ecc8ca01ee7d3722e9adcd9de8a1ba6a10a50809e0b`. The final selection SHA-256 is `ec79fea7c098e6711b7b1102475d2d0ea9a25b6c4bbdd1ae803b75db0889e460`. [Exact launch receipts](archive/campaign/launch/confirm) · [Runtime provenance](archive/campaign/confirm) · [Corpus manifest](archive/campaign/corpus/corpus-manifest.json) · [Frozen selection](archive/campaign/selection.json)

To rebuild the decision record and figure, run the following from the repository root with `httpx`, `PyYAML`, `prometheus-client` and Matplotlib installed. The published render used Python 3.13.5 and Matplotlib 3.11.1. The temporary checkout pins the original grouped decision implementation and leaves the current checkout available. The command reads only the report, selection and five correctness records and requires no GPU or 8B inputs.

```bash
report=results/70b/dspark-paired/campaign-20261202/confirm
rebuild=$(mktemp -d)
git worktree add --detach "$rebuild/decisions-source" f2676ac094d93ffe79be7ee346b5f3ad358d614e
PYTHONPATH="$rebuild/decisions-source/src" MPLBACKEND=Agg python3 "$report/render.py" \
  --archive "$report/archive" --out "$rebuild/result"
cmp "$report/decisions.json" "$rebuild/result/decisions.json"
git worktree remove "$rebuild/decisions-source"
```

On Clariden, rebuild the per-cell reduction from the raw CAPSTOR campaign using its source tarball and a new output path. Authorized users can reproduce the measurement itself using a fresh campaign directory and the pinned source, inputs, environment, and launch receipts. [Original harness at the serving commit](https://github.com/swiss-ai/apertus-speculative-decoding/blob/58a2be4eaa782851d94614b8648539ab776c64fc/experiments/system-70b/dspark-paired/README.md)

```bash
raw=/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/dspark-paired-70b-20261202
rebuild=$(mktemp -d)
tar -xzf "$raw/code-58a2be4ea.tar.gz" -C "$rebuild"
PYTHONPATH="$rebuild/src" "$HOME/venvs/apertus-bench/bin/python" \
  -m apertus_bench.dspark_paired report --size 70b \
  --root "$raw/campaign/confirm" --selection "$raw/campaign/selection.json" \
  --out "$rebuild/confirmation-report.json"
cmp "$raw/campaign/confirmation-report.json" "$rebuild/confirmation-report.json"
```
