# Apertus 1.5 8B DSpark thinking-on provenance

The exported head is Yu Zhu's October 10 epoch-10 checkpoint at global step
587,541. The release retains the exact config, trainer command, run
configuration, Speculators patch, training state and final validation metrics.
The release verification rehashed every source file and checked the
safetensors header on Clariden. It matches the checkpoint manifest recorded
during earlier serving. [Verification receipt](artifact-verification.json)
· [Earlier serving identity record](https://github.com/swiss-ai/apertus-speculative-decoding/blob/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/results/8b/sampling/recovery-20261027/README.md)

Zhu reported manually copying the final epoch checkpoint and comparing each
file byte for byte with `cmp`. The run notes and shared-folder README record
the export.

Zhu reported approximately **1,660 allocated GPU-hours** on Daint from Slurm
`sacct`, including charged failed and stalled jobs. The rounded components
are 149 GPU-hours for response regeneration, 5 for data preparation, 1,398
for drafter training and 108 for an abandoned first attempt whose hidden-state
extraction servers had an 8,192-token context limit. The release archive is
awaiting job IDs and raw accounting output for independent reconciliation.

The target is `swiss-ai/Apertus-v1.5-8B` at
`a411d838600baf0e3635a3daf66fb7c55fc97bb6`. The target generated the
Open-PerfectBlend training answers with thinking on. The original regeneration
script and the corpus audit preserve the target, template, data revisions and
mask contract. [Regeneration script](https://github.com/swiss-ai/apertus-speculative-decoding/blob/3700066c10c4e1d2e33691a6904a8b8bda4d76e3/methods/dspark/jobs/apertus_opb_regen_think.sh)
· [Target contract](https://github.com/swiss-ai/apertus-speculative-decoding/blob/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/targets/8b/contract.json)

The regenerated corpus SHA-256 is `a2444eaed8ec05930b3b3f3ff11981ef5fe043e456f1f9bb2b368db36f0d4227`. The audit preserves the frozen Open-PerfectBlend revision, target template and tokenizer hashes, and the assistant-token mask counts. [Corpus audit and counts](https://github.com/swiss-ai/apertus-speculative-decoding/blob/145a8fc295bb856f8202f115b08553ff06f03520/docs/release/dspark-template-audit.md)

The trainer's `make_opb_shards.py` assigned source conversation IDs by position
after filtering and a seed-0 shuffle. Regeneration preserved the conversation
ID, assistant-turn ID and rendered token IDs. `val_rows.tsv` maps the saved
validation rows. Zhu reports that the training-row mapping can be reconstructed
in the fixed preparation order used by `val_ids.py`. The archive is awaiting
full source and training-row tables. The trainer extracted hidden states on
the fly, without persisting them.

## Historical benchmark records

- The October 11 math/code probe ran job 3640469 with TP1 and k=7, the pinned
  Swiss AI vLLM image (engine version `0.23.1rc1.dev1029+ga601a9d99`) and
  source overlays enabled. The archived cells include all request timings,
  output hashes, metrics snapshots, metadata and the engine argument receipt.
  All 64 request rows in each of the matching DSpark and plain arms have null
  output text. [DSpark raw probe](https://github.com/swiss-ai/apertus-speculative-decoding/tree/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/results/8b/loadtest/apertus15-8b-dspark-k7-loadtest-20261011T215738Z)
  · [Plain raw probe](https://github.com/swiss-ai/apertus-speculative-decoding/tree/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/results/8b/eagle/probe-think/apertus15-8b-baseline-probe-think-think1-20261011T155210Z)
  · [DSpark launcher and overlay list](https://github.com/swiss-ai/apertus-speculative-decoding/blob/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/methods/dspark/launch/dspark.sh)
- The October sampling recovery includes raw request timings, token counts, output checksums, metric snapshots, launcher metadata and runtime patch and overlay copies. It used the same verified 8B head. [Recovered raw cells](https://github.com/swiss-ai/apertus-speculative-decoding/tree/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/results/8b/sweeps/topk-think-20261022T122311Z)
  · [Patch and launcher references](https://github.com/swiss-ai/apertus-speculative-decoding/tree/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/results/8b/sampling/recovery-20261027/source-recovery)
