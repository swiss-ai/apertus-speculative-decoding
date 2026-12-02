# Apertus 1.5 8B DSpark thinking-off provenance

The exported head is Yu Zhu's October 4 epoch-10 checkpoint at global step
249,408. The release retains the exact config, trainer command, run
configuration, Speculators patch, training state and final validation metrics.
The release verification rehashed every source file and checked the
safetensors header on Clariden. It matches the checkpoint manifest recorded
during earlier serving. [Verification receipt](artifact-verification.json)
· [Earlier serving identity record](https://github.com/swiss-ai/apertus-speculative-decoding/blob/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/results/8b/sampling/recovery-20261027/README.md)

Zhu reported manually copying the final epoch checkpoint and comparing each
file byte for byte with `cmp`. The run notes and shared-folder README record
the export.

Zhu reported approximately **725 allocated GPU-hours** on Daint from Slurm
`sacct`, including charged failed and stalled jobs. The rounded components
are 34 GPU-hours for response regeneration, 2 for data preparation and 688
for drafter training. The release archive is awaiting job IDs and raw
accounting output for independent reconciliation.

The target is `swiss-ai/Apertus-v1.5-8B` at
`a411d838600baf0e3635a3daf66fb7c55fc97bb6`. The target generated the
Open-PerfectBlend training answers with thinking off. The original regeneration
script and the corpus audit preserve the target, template, data revisions and
mask contract. [Regeneration script](https://github.com/swiss-ai/apertus-speculative-decoding/blob/3700066c10c4e1d2e33691a6904a8b8bda4d76e3/methods/dspark/jobs/apertus_opb_regen.sh)
· [Target contract](https://github.com/swiss-ai/apertus-speculative-decoding/blob/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/targets/8b/contract.json)

The regenerated corpus SHA-256 is `4646e44dba15f4898d3589ec3cb1f054e1cb0cda69f8a1c99ebaf9dc5e50a286`. The audit preserves the frozen Open-PerfectBlend revision, target template and tokenizer hashes, and the assistant-token mask counts. [Corpus audit and counts](https://github.com/swiss-ai/apertus-speculative-decoding/blob/145a8fc295bb856f8202f115b08553ff06f03520/docs/release/dspark-template-audit.md)

The trainer's `make_opb_shards.py` assigned source conversation IDs by position
after filtering and a seed-0 shuffle. Regeneration preserved the conversation
ID, assistant-turn ID and rendered token IDs. `val_rows.tsv` maps the saved
validation rows. Zhu reports that the training-row mapping can be reconstructed
in the fixed preparation order used by `val_ids.py`. The archive is awaiting
full source and training-row tables. The trainer extracted hidden states on
the fly, without persisting them.

## Historical benchmark records

- The November 22 sweep ran job 4004240 with the production image and four source overlays. The run tree contains the launch receipt, image and overlay digests, exact benchmark settings and per-cell metadata and summaries. The raw archive digest and file manifest preserve the complete cluster archive. [Run tree](https://github.com/swiss-ai/apertus-speculative-decoding/tree/8a58d3625d5e3d36070e2328d015b2c52759b24a/results/8b/k-headline/controlled-20261122T172956Z)
  · [Image and overlay receipt](https://github.com/swiss-ai/apertus-speculative-decoding/blob/8a58d3625d5e3d36070e2328d015b2c52759b24a/results/8b/k-headline/controlled-20261122T172956Z/launch-manifest.json)
  · [Raw archive digest](https://github.com/swiss-ai/apertus-speculative-decoding/blob/8a58d3625d5e3d36070e2328d015b2c52759b24a/results/8b/k-headline/controlled-20261122T172956Z-raw.tar.gz.sha256)
- The November 29 check used the live pod with the benchmark client's direct route. The run tree preserves counters, cell summaries, corpus identity and pod records. [Live run tree](https://github.com/swiss-ai/apertus-speculative-decoding/tree/8a58d3625d5e3d36070e2328d015b2c52759b24a/results/8b/k-headline/live-20261129T144600Z)
- The October sampling recovery includes raw request timings, token counts, output checksums, metric snapshots, launcher metadata and runtime patch and overlay copies. It used the same verified 8B head. [Recovered raw cells](https://github.com/swiss-ai/apertus-speculative-decoding/tree/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/results/8b/sweeps/topk-off-20261022T122308Z)
  · [Patch and launcher references](https://github.com/swiss-ai/apertus-speculative-decoding/tree/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/results/8b/sampling/recovery-20261027/source-recovery)
