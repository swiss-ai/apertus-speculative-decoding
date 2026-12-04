# Apertus 1.5 70B thinking-data comparison

This campaign asks whether one epoch of 70B thinking-on examples or a mixture of thinking-on and thinking-off examples produces a better DSpark drafter under each native request mode. Both new heads use the same 70B verifier and optimization budget. The paired serving experiment also measures the existing ten-epoch thinking-off head. Its training duration differs from the two new heads.

## Corpus

The source is `mlabonne/open-perfectblend@af60f3c18201652a83a93f46fcfee1b646ba3df7`. Job 4107356 checked the six parquet SHA256s, reproduced the seed-0 shuffle and compared all four source-count manifests with the frozen reference. There are 1,358,781 conversations, 1,822,486 literal user turns and eight empty user entries. The historical Speculators extractor numbers the 1,822,478 nonempty user turns consecutively within each conversation. All 1,751,728 historical off-mode rows map to those prefixes. The largest user entry has 27,712 characters, and the longest source conversation has 36 user turns.

The teacher is `swiss-ai/Apertus-v1.5-70B@aeba489e0809b4d72f8fc69701af66cd545f7ec3`. The native template SHA256 is `d23af2850029e9df88bb017e06e0c14a0462604588f1dbe4f519cdfac3e260e0`. Sampling uses temperature 0.7, top-p 0.8, top-k 20, an 8,192-token output cap and a deterministic seed per original turn. Every on-mode request uses `enable_thinking=true`. A generated direct answer is a valid on-mode completion. Every previous visible answer enters the next turn. Private reasoning stays in its own row. An incomplete answer marks its descendants, and a prompt exhausting the model context gets an explicit receipt.

The restricted store is `/capstor/store/cscs/swissai/infra01/speculative-decoding/dspark-opb-70b-thinking-on-dec04`. The old 70B thinking-off JSONL has SHA256 `91b9f8f8dd28b790357919ec884c8dbfa9579d67200611a525b915dd174bd7fd`. Its validation-ID file has SHA256 `3fed194c0e48ccfbd1860dc1b453701adb0b84f9ec235b0c198ccff7ad1cb780`. A conversation with any historical validation turn belongs to the held-out partition, which contains 168,976 distinct conversations.

## Preregistered comparison

- Train one fresh five-layer DSpark head per arm on Beverin at the historical 16-node, 32-data-rank setting, with block size 8, Markov rank 256, learning rate 0.0006, 8,192 positions per rank, 512 maximum anchors and optimizer seed 42.
- Both arms include the same original eligible training turns exactly once. Eligible on-mode samples have a complete visible answer, clean ancestry, terminal EOS and at most 8,192 native input-plus-completion tokens. Keep full prompt, answer and reasoning boundaries on each admitted row. Count every rejected reason against the full source census.
- Select mixed-mode assignments by original conversation. Switching requires a clean historical off-mode response for every admitted turn in that conversation. Target half the training examples in off mode while balancing aggregate prompt and supervision tokens. If this fraction is infeasible, compute the maximum feasible fraction under both constraints. Record the actual fraction, mode-specific token counts and length histograms. Both arms share the held-out validation rows.
- Equal effective optimizer steps, consumed examples and supervised tokens are mandatory. The allowed relative difference in unpadded input tokens is 0.01%. Pack all rows exactly once using longest-first load balancing at a common number of distributed updates. Record and check the fingerprint of each delivered native batch before its optimizer update. A finite, validated one-epoch checkpoint and every expected rank receipt are required for export.
- Evaluate both exported heads on native thinking-on and thinking-off requests against the historical reference. Keep the same evaluation protocol, prompts and operating points across arms. Judge the comparison from paired serving evidence, with the reference's different training duration and any correctness failures reported.

## Initial pilot

Clariden job 4107424 sampled 192 source conversations and returned all 260 requested turns with zero conversation errors. It generated 541,238 completion tokens in 272.7 seconds of client time. Of 260 completions, 183 opened a reasoning block, 166 closed one and 18 reached the length cap. The natural stops and length caps in this small sample do not establish corpus-wide rates. Wall time including model load, compilation and teardown was 1,197 seconds on four GH200s. At the measured client rate, extrapolating these 192 conversations gives roughly 2,100 GH200-hours for generation before per-deployment startup. The short pilot includes the final partially occupied batch.

The revised 262,144-context pilot is job 4107741. Full generation uses 256 immutable source parts and a 12-hour limit per Clariden array task. A part receipt seals completed attempts by size and SHA256. Full coverage additionally verifies every ordered original conversation ID, every nonempty user turn, all native runtime fingerprints and every sealed attempt. A generated direct answer, a truncated output, and an unrenderable turn each have distinct accounting.

## Source and outputs

The submission and validation entry points are under `methods/dspark/train/thinking-on/`. The restricted campaign directory holds frozen source archives, Slurm scripts, resolved environments, per-node serving logs and the token-level records. Final heads appear under `heads/on-only` and `heads/mixed` after source-to-export validation. Their receipts distinguish the combined checkpoint manifest SHA256 from the weight-file SHA256 and bind actual training budgets, exact held-out population and dataset manifests to the exported weights. 
