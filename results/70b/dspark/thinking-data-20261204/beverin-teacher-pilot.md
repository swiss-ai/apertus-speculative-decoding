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
