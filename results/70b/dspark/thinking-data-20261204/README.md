# Apertus 1.5 70B thinking-data comparison

This campaign asks whether one epoch of 70B thinking-on examples or a mixture of thinking-on and thinking-off examples produces a better DSpark drafter under each native request mode. Both new heads use the same 70B verifier and optimization budget. The paired serving experiment also measures the existing ten-epoch thinking-off head. Its training duration differs from the two new heads.

## Corpus

The source is `mlabonne/open-perfectblend@af60f3c18201652a83a93f46fcfee1b646ba3df7`. Job 4107356 checked the six parquet SHA256s, reproduced the seed-0 shuffle and compared all four source-count manifests with the frozen reference. There are 1,358,781 conversations, 1,822,486 literal user turns and eight empty user entries. The historical Speculators extractor numbers the 1,822,478 nonempty user turns consecutively within each conversation. All 1,751,728 historical off-mode rows map to those prefixes. An independent token check matched all 18 historical user suffixes from the eight conversations with empty entries. The largest user entry has 27,712 characters, and the longest source conversation has 36 user turns.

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

Job 4107741 completed the revised native 262,144-context pilot in 1,448 seconds on four GH200s. It returned all 260 turns across 192 conversations, with 538,909 generated tokens in 318.6 seconds. Of those turns, 184 opened a reasoning block, 167 closed one, 19 ended at the output limit with an incomplete answer and three inherited incomplete ancestry. The longest rendered prompt was 12,620 tokens. The restricted native probe, checkpoint hashes and sealed output passed all admission checks for generation commit `49a461c01`. The machine-readable pilot receipts are in `pilots/`.

Extrapolating the revised pilot gives approximately 2,505 GH200-hours before model startup and 2,826 GH200-hours with one comparable startup per full shard. The pilot ends with a small number of active requests. Full-shard throughput will give a more representative cost estimate.

The revised pilot included 21 held-out conversations. Among the remaining rows, 203 thinking-on examples qualified for training, and 181 had a switchable whole-conversation match. A continuous relaxation of the training constraints admitted at most 23.02% off-mode examples. That solution assigned 11.62% of supervised tokens to the off mode. These are aggregate pilot bounds before integer assignment. The full census determines what fraction training can use. The restricted store retains the calculation in `provenance/pilot-mix-diagnostic.py` with SHA256 `d1dbd73448acfaca551d4f699e21bdf338a7d302f111458047230c1e83d1dc50`.

Clariden array 4108136 covers all 256 immutable source parts, with up to eight simultaneous tasks in the normal partition. Each task requests one four-GH200 node for up to 12 hours. A part receipt seals completed attempts by size and SHA256. Full coverage additionally verifies every ordered original conversation ID, every nonempty user turn, all native runtime fingerprints and every sealed attempt. A generated direct answer, a truncated output, and an unrenderable turn each have distinct accounting.

## Source and outputs

The submission and validation entry points are under `methods/dspark/train/thinking-on/`. The restricted campaign directory holds frozen source archives, Slurm scripts, resolved environments, per-node serving logs and the token-level records. Final heads appear under `heads/on-only` and `heads/mixed` after source-to-export validation. Their receipts distinguish the combined checkpoint manifest SHA256 from the weight-file SHA256 and bind actual training budgets, exact held-out population and dataset manifests to the exported weights.

## Matched platform pilot

The Beverin pilot uses the same first 192 conversations from part 000 as the revised Clariden pilot, job 4107741. Both backends use four accelerators, BF16, native thinking-on formatting, the same turn seeds and the full 262,144-token context. Each deployment separately verifies the released model and records its own runtime and image. Sampling can produce different completions on the two platforms.

Run the aggregate comparison on the restricted store after both pilots seal. The fourth argument is a new JSON output path. On Beverin, `finish-beverin-pilot.sh CAMPAIGN PILOT_REVISION JOB_ID` waits for successful Slurm accounting, certifies the pilot and publishes the verified comparison at `teacher-handoff/pilots/JOB_ID/paired-platform.json`.

```sh
python3 methods/dspark/train/thinking-on/compare_pilots.py \
  "$clariden_pilot" "$beverin_pilot" "$source_part" "$new_aggregate"
```

The comparison verifies each runtime identity against the sealed attempts, checks the published Clariden receipt and rechecks Beverin’s completion certificate against its GPU launch, released weights and successful final-context-slot probe. It then joins turns by original conversation and turn index. It checks exact prompt tokens on initial requests and on later requests whose preceding raw completions are identical. It compares reasoning markers, incomplete answers, output caps, unclean ancestry and the training row filters across all pilot turns before the held-out split. Each flag reports how often both platforms, one platform, or neither satisfied it. Report end-to-end Slurm elapsed time separately from the client generation interval. The readout gives generation tokens/s for pilots completed in one attempt. A resumed run's interval covers only its last attempt.

In an earlier TP4 plain-decoding sweep on 128 held-out OpenPerfectBlend prompts, Clariden and Beverin delivered 1,343 and 689 output tokens/s at concurrency 32, and 2,234 and 1,015 at concurrency 64. That sweep used greedy decoding and a different Beverin runtime. For corpus placement, use completed conversations per allocated node-hour from the native pilots and full shards, including startup and retries, together with the number of nodes each cluster can actually supply. The matched serving benchmarks use one platform per comparison. [Prior paired 70B measurements](https://github.com/swiss-ai/apertus-speculative-decoding/blob/5cfb73bc9406cebf85397ddcee124e0caf9a1e7b/results/70b/sweeps/dspark-alps-1epoch-clariden-vs-beverin.md)
