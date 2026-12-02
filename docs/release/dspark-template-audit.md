# Apertus DSpark chat template and reasoning audit

The 8B thinking-on head received explicit reasoning in **1,534,286 of
1,578,724 training rows (97.19%)**. The 8B thinking-off head received it in **92
of 1,628,715 rows (0.0056%)**. Thinking-off strongly suppresses the deliberation
format. The measured corpus still contains a small number of such spans.
The 70B thinking-off data contained one complete 168-token reasoning span
in 1,576,555 training rows. [8B aggregate receipt](dspark-template-audit-8b-counts.json)
· [70B aggregate receipt](dspark-template-audit-70b-counts.json)

## Original Open-PerfectBlend answers

The audit scanned all six parquet files of Open-PerfectBlend at
`af60f3c18201652a83a93f46fcfee1b646ba3df7`. Their SHA-256 hashes match the
archived source check. The 1,420,909 conversations contained 1,822,492 original
assistant turns. Yu's filtering and seed-0 shuffle kept 1,358,781 conversations and
1,822,486 of those assistant turns before regeneration. The original assistant
turns served as audit inputs. Speculators dropped their text and requested
new replies from the target. [Pinned dataset](https://huggingface.co/datasets/mlabonne/open-perfectblend/tree/af60f3c18201652a83a93f46fcfee1b646ba3df7)
· [Source check](https://github.com/swiss-ai/apertus-speculative-decoding/blob/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/results/8b/eagle/data-perfectblend/check.json)
· [Regeneration source](https://github.com/vllm-project/speculators/blob/7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00/src/speculators/cli/regenerate_responses.py)

Zero original assistant turns contained the explicit block markers searched
(`<think>`, Apertus inner markers, `<analysis>`, `<reasoning>`, or `[THINK]`).
**171** turns matched a line heading labelled “Reasoning”, “Chain of thought”,
or “Thought process”. Source answers can contain worked solutions in ordinary
prose. The heading count measures explicit labels, and the marker count
measures the listed formats. Estimating reasoning expressed in prose would
require separate annotation.

## 8B prepared data

Counts come from the original regeneration files and saved loss masks. The
audit reapplied the exact 8,192-token passthrough truncation and drop rule and
matched validation membership against the archived `val_ids.txt`. The historical
8B Arrow directories are in the trainer's private scratch path. The archive
includes Yu's validation-row mapping and its recorded input-ID check, which
compared prepared Arrow rows against their predicted original JSONL rows. This
audit used the JSONL and mapping to reconstruct the prepared 8B rows.
[Preparation source](https://github.com/vllm-project/speculators/blob/7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00/src/speculators/data_generation/preprocessing.py)

A supervised reasoning span starts at Apertus inner-prefix token 32 and ends
at inner-suffix 33 or the saved completion boundary. Reasoning-token counts
exclude both delimiters. The aggregate receipt reports closed and unclosed
spans separately, as well as the presence of inner markers in masked context.
A row is one regenerated assistant turn with its preceding context. Mask 1
makes a token eligible for supervision. The trainer samples anchors within
the eligible regions.

| 8B prepared split | Rows | Rows with supervised reasoning tokens | Supervised reasoning tokens | All supervised tokens |
| --- | ---: | ---: | ---: | ---: |
| Thinking-off train | 1,628,715 | 92 | 117,932 | 840,385,965 |
| Thinking-off validation | 180,969 | 5 | 7,754 | 93,398,300 |
| Thinking-on train | 1,578,724 | 1,534,286 | 1,963,537,537 | 2,583,058,217 |
| Thinking-on validation | 175,414 | 170,419 | 218,764,566 | 287,767,961 |

The off file has 1,809,684 rows, all within 8,192 tokens. The on file has
1,754,143 rows. Preparation held the 8,192-token limit on 124,312 retained
rows and discarded five whose prompt filled the training window. In every raw
row, BOS (1) opened the prompt, assistant-start (67) ended it and the recorded
prompt length agreed with the zero-to-one mask transition. The developer
deliberation setting matched the regeneration mode. Every raw `stop` completion
ended in a supervised EOS token, generally assistant-end (68) with tools
suffix (72) also observed. Length-stopped replies can lack a terminal EOS,
and clipping can remove it. The observed role boundaries used system IDs
61/62, developer 63/64, user 65/66 and assistant 67/68. [Target token contract](https://github.com/swiss-ai/apertus-speculative-decoding/blob/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/targets/8b/contract.json)

### Reconstructing 8B row relationships

The audit independently joined two source examples across these stages. The
trainer described the reconstruction method for both modes.

| Relationship | Recorded evidence and reconstruction |
| --- | --- |
| Original Open-PerfectBlend row to conversation ID | `make_opb_shards.py` reads the pinned parquet files in sorted order, keeps conversations with at least two messages and a nonempty leading user turn, then shuffles with seed 0. `opb-NNNNNNN` reflects the resulting position. The original row can be recovered by rerunning the filter and shuffle and checking conversation text. |
| Conversation to regenerated assistant turn | Each saved row has an `id` in the form `opb-NNNNNNN_genK`, a `primary_id` identifying the conversation, and the rendered `input_ids`. Each row represents one assistant turn. |
| Regenerated row to prepared example | `val_rows.tsv` records the validation mapping. `val_ids.py` uses the fixed preparation order, which the trainer checked token by token. That order can also be used to reconstruct the full training-row map. |

The release archive is awaiting the complete original-row and training-row
tables. The audit verified the validation membership and reconstructed the
prepared rows using the saved JSONL loss masks. The trainer extracted hidden
states on the fly, without persisting them.

## 70B prepared data

The audit read all 75 saved Arrow shards used in the 70B epoch-10 run. The
Arrow state and dataset metadata hashes match the final training and
validation deployments. The regenerated JSONL permutation reproduces all
175,173 saved validation positions. The target revision is
`aeba489e0809b4d72f8fc69701af66cd545f7ec3` and its tokenizer and template
hashes match the 8B target's. [Training provenance](https://github.com/swiss-ai/apertus-speculative-decoding/tree/57091f5ba791245aa11286e1f375db9ab776dd3e/release/dspark/70b-off/run-provenance)
· [70B aggregate receipt](dspark-template-audit-70b-counts.json)

| 70B prepared split | Rows | Rows with supervised reasoning tokens | Supervised reasoning tokens | All supervised tokens |
| --- | ---: | ---: | ---: | ---: |
| Thinking-off train | 1,576,555 | 1 | 168 | 1,272,338,511 |
| Thinking-off validation | 175,173 | 0 | 0 | 141,476,874 |

All prepared rows started with BOS, and assistant-start ended each masked
prompt. One train row contained a complete nonempty inner span. A further
138 train rows and 18 validation rows contained a supervised inner-suffix
marker without a corresponding inner-prefix, so those markers carry loss
but contribute no delimited reasoning tokens. Assistant-end and tool suffix
were the observed terminal EOS tokens, with 1,709,898 prepared rows
ending in one of the two.

## One single turn and one multi-turn source trace

Both examples were joined from the original parquet position through the
seed-0 shuffle to the archived 8B target completions. Their user turns
matched the original after whitespace normalization. The regenerated single
turn reached EOS in both modes. Only the on run produced a delimited
reasoning span. In the multi-turn trace, the first regenerated completion
and EOS appeared token for token in the second request's prompt in both modes.
The on run's earlier inner span remained in that prompt. The entire earlier
reply had mask 0 there. The newly generated block, final answer and EOS had
mask 1 on that row. The original assistant reply was replaced in both modes.
The same single turn and first two turns of the multi-turn case were also
traced through the 70B regeneration. All three token sequences and loss masks
matched the exact prepared Arrow rows. The source user turns matched after
whitespace normalization, the regenerated replies had deliberation disabled,
and each completion had supervised EOS with no explicit reasoning span.
The structural traces and original row references are archived on Clariden.

The following invented example illustrates the observed format. Tokens in
the prompt column use loss mask 0. The generated suffix uses loss mask 1 up
to any clipping boundary.

| Example | Prompt, mask 0 | Generated suffix, mask 1 |
| --- | --- | --- |
| Single, thinking off | BOS · system and developer roles (`Deliberation: disabled`) · user `What is 2 + 3?` · assistant-start | `5` · assistant-end |
| Single, thinking on | BOS · system and developer roles (`Deliberation: enabled`) · user `What is 2 + 3?` · assistant-start | inner-prefix · `Add two and three.` · inner-suffix · `5` · assistant-end |
| Multi-turn, thinking on, second row | The same setup and user turn, then the previous regenerated assistant turn including the inner markers and assistant-end. The next user asks `Now add 4.`, followed by assistant-start. | inner-prefix · `Start with five and add four.` · inner-suffix · `9` · assistant-end |

## Audit provenance

The read-only audit scanned the same source parquet files and project-store
JSONL bytes using
[`dspark_template_audit.py`](../../tools/release/dspark_template_audit.py) at
`eb9f3a3c0586773642c0a7809e913a8a5c82fa2c`. Clariden job **4083340** completed
in 181 seconds. It requested 16 CPU cores and no GPUs. The exclusive node
allocation included four GPUs (0.20 allocated GPU-hours), and the audit used
CPU only. The job receipt, script and private row references are preserved
under `results-archive/dspark-8b-template-audit-4083340` in Swiss AI project
storage. The shareable JSON has complete file SHA-256s, split counts and
tokenizer/template hashes.

Clariden job **4083403** scanned the 70B Arrow corpus with
[`dspark_template_audit_70b.py`](../../tools/release/dspark_template_audit_70b.py)
at `a9cc2d4173db8b89e4bc9c2fa3bd6338f1519da3` and the archived 8B trace references. The job completed in 86
seconds on CPU, with four GPUs in the exclusive allocation (0.096 allocated
GPU-hours). Its hash-verified artifacts are in
`results-archive/dspark-70b-template-audit-4083403`.
