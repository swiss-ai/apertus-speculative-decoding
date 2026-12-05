# Native 70B teacher pilot on Beverin

Can Beverin MI300A serve the approved Apertus 1.5 70B thinking-on teacher and
generate the same 192-conversation part-000 selection with verified native
rendering, sealed conversation coverage, and intact reasoning tokens? The
pilot uses four MI300A accelerators on one node and the project's native
Apertus ROCm image. The native model, revision, template, prompt extraction,
seed, sampling, request budget, and output rows follow the approved Clariden
pilot 4107741. ROCm runtime, collective settings and memory headroom are
platform-specific. Any seeded sampled-output differences are measured.

The preflight checks the local model and tokenizer against the released bytes
and the admitted Clariden weight hashes. The unchanged generation checks
require exact local/server prompt token IDs for every generated turn, correct
synthetic native mode probes with recoverable reasoning IDs, and sealed output
covering all 192 conversations and 260 user turns. Separately, a synthetic
generation request fills the last slot in the 262,144-token context to check
the dynamic completion budget. Compare first-turn prompt IDs exactly with
Clariden and report completion and eligibility differences. Compare steady
generation throughput, initialization and overall GPU-hours. This is a
bounded pilot on one node.

A pilot's `READY.json` seals its corpus output. `PILOT_COMPLETE.json` also
binds the same job's successful boundary probe, native thinking-mode probe,
released target and runtime manifest. Pilot admission requires both the
attestation and a completed Beverin Slurm job. The first submission used
runtime commit `6bb2c5cc0c0258d63760bdb947788d25adf4bfd2`. The committed
certifier can attest its preserved records after Slurm completes successfully.

## Results

Beverin job 777882 completed on four MI300A accelerators on node `nid002482`.
The same released model and tokenizer generated 260 of 260 user turns for
192 conversations on both platforms. All 192 first-turn prompt token sequences
matched exactly. Across 194 turns with the same preceding history, all prompt
token sequences and 14 sampled completions matched exactly. The paired check
verified all 260 per-turn seeds. Both native thinking-mode probes and all
teacher weight, tokenizer, template and runtime digest checks passed.

| Measurement | Clariden 4107741 | Beverin 777882 |
|---|---:|---:|
| Completion tokens | 538,909 | 547,688 |
| Generation seconds, excluding engine startup and synthetic probes | 318.59 | 1,834.23 |
| Completion tokens/s during generation | 1,691.55 | 298.59 |
| Serve command to healthy service, seconds | 1,033 | 1,378 |
| Slurm wall time, seconds | 1,448 | 4,115 |
| Completion tokens/s over the allocation | 372.17 | 133.10 |
| GPU-hours over the allocation | 1.609 | 4.572 |
| Turns with native inner prefix / suffix | 184 / 167 | 181 / 162 |
| Length-capped turns | 19 | 17 |
| Incomplete answers | 19 | 20 |
| Turns passing the row training filters before the held-out split | 235 | 231 |

Beverin's allocation includes the same-job boundary probe. It sent exactly
262,143 native prompt tokens and received one completion token with a
one-token dynamic cap and a `length` finish in 607.28 seconds. From Slurm
allocation to the corpus seal alone, Beverin took 3,446 seconds (3.829
GPU-hours, 158.93 completion tokens/s). The original Clariden matched pilot
checked native thinking-on and thinking-off modes and served with the same
configured 262,144-token context.

The native ROCm runtime was vLLM `0.26.0+apertus1p5.rocm`, torch
`2.11.0+gitd0c8b1f`, HIP `7.2.53211`, and Swiss AI transformers revision
`3797303dda74844e3d1f8977ff5518bb91f818b4`. The engine used `ROCM_ATTN`
with the Triton paged attention implementation and Python xIELU. On Beverin,
artifact verification took 120 seconds, the slowest rank loaded for 829.82
seconds, and engine profile and warmup took 324.43 seconds including 62.03
seconds of compilation. The 876,688-token GPU KV cache can hold 3.34
full-length requests by the engine's capacity calculation. Across 134 memory
samples we observed 107,667 MiB peak used accelerator memory per card and
32.1 GB minimum available node memory. No memory or source coverage errors
occurred.

Beverin's measured completion rate was 17.7% of Clariden's on this same
192-conversation workload. The first separate full Clariden shard (part 004,
job 4111253) generated 14,034,011 completion tokens for 5,308 conversations at
4,018.48 tokens/s during generation and 3,223.99 tokens/s over its allocation
of 4,353 seconds (4.837 GPU-hours). The small pilot and full shard have
different concurrency profiles. The overflow controller extrapolated from
the Beverin pilot's conversation rate and estimated 14.72 hours for a full
shard against a 12-hour allocation. The assessment at 06:36 CET rejected
the transfer, leaving the source array as the producer. The assessment is
recorded under `teacher-handoff/decisions/overflow-777882`, and there is no
measured Beverin full-shard rate.

The protected campaign root is
`/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04`.
Beverin launch commands, logs, original token records and the verified runtime
manifest are under `pilots-beverin/6bb2c5cc0c0258d63760bdb947788d25adf4bfd2`.
The job command and frozen source archive are under
`provenance/beverin-runtime`. The paired aggregate is under
`teacher-handoff/pilots/777882/paired-platform.json`.

| Artifact | SHA-256 |
|---|---|
| Native ROCm SquashFS | `6dd67fb56d2f27aea7abd6d96b6df1ea95a6f74031829f530866a8131a4e7ab3` |
| Runtime manifest | `ec0c5b48765d5a861f43ba97ab63e8ba324a5061d2e7812bd18f5b4def1fa66b` |
| Frozen source archive | `08bfe476fa9ab611bb3d8c2e81c631da3d9e096a8c3d4ab844fcab0f004637a7` |
| Corpus seal | `38021a334a012637eea1951047055574c50228156eb73fc70bba34b645748306` |
| Native context probe | `469b1c62f72b705352ae35c52ed2ceccec5fb5a77c272cb903cd35232693dff8` |
| Pilot attestation | `f3161028facb0a9e8809482b6be34ac58a66399bd08e60e29843b9f012861b26` |
| Paired aggregate | `479942c8dfa4494ee990fc976ba6d20f44f0b1eb57379b4bf567a19c30ee7130` |
