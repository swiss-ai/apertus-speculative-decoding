# Run Apertus 1.5 with a DSpark drafter

The target's chat template controls thinking. Pick the draft head that matches
the target size, revision and mode, then send `chat_template_kwargs` with
`enable_thinking` on each request. The target verifies draft tokens. Acceptance
and speed depend on the request and load.

| Use | Model card | Starting draft length | Request setting |
| --- | --- | ---: | --- |
| Apertus 1.5 8B, general serving | [8B thinking-off](../../../release/dspark/8b-off/README.md) | 3 | `enable_thinking: false` |
| Apertus 1.5 8B, reasoning | [8B thinking-on](../../../release/dspark/8b-on/README.md) | 7 | `enable_thinking: true` |
| Apertus 1.5 70B, TP4 | [70B thinking-off](../../../release/dspark/70b-off/README.md) | 3 | `enable_thinking: false` |

| Runtime | Apertus 1.5 target | DSpark status |
| --- | --- | --- |
| Swiss AI vLLM | Pinned 8B TP1 and 70B TP4 targets | All three pairs have historical serving measurements on `0.23.1rc1.dev1029+ga601a9d99` with overlays. The model cards give the pinned Docker recipe and document fresh-download qualification. [Build and launcher](https://github.com/swiss-ai/apertus-speculative-decoding/tree/d8493b7d3eaeb24c689c9bd9fd8db38e12902d28/serving/release) |
| Upstream vLLM | Apertus 1.5 work is tracked in the model PR | First version verified for these drafters pending. [Apertus 1.5 PR](https://github.com/vllm-project/vllm/pull/50496) |
| SGLang | Apertus 1.5 model integration under review | DSpark pairing pending. Qualification starts with the plain 8B target and the 8B thinking-off head. [Apertus 1.5 PR](https://github.com/sgl-project/sglang/pull/32979) |
| llama.cpp | Experimental text-only Apertus 1.5 8B workshop build | 8B thinking-off only. The F16 conversion matched the reference top three on all eight first-draft slots. The four-vCPU VM measured about 1.2×. Laptop CPU speed is workload dependent. [Workshop setup and results](https://github.com/FarukZahiragic/apertus-local/blob/4f77e81f02a104af94359ddccdd913e8ff0d6170/docs/ARCHITECTURE.md#speculative-decoding-dspark-and-eagle-31-experimental) |
| Transformers | Target use is documented by Apertus | DSpark acceleration unverified for this release. [Target instructions](https://huggingface.co/swiss-ai/Apertus-v1.5-8B#transformers) |
| LM Studio | Apertus 1.5 lists compatible target GGUFs | DSpark acceleration unverified for this release. [Target quantizations](https://huggingface.co/models?other=base_model:quantized:swiss-ai/Apertus-v1.5-8B) |
| Native MLX | Community text-only 8B conversions use `mlx-lm` | DSpark acceleration unverified for this release. [Conversion and loader](https://huggingface.co/m1rkocasu/Apertus-v1.5-8B-text-MLX-8bit) |

For a serving check, first measure repeat greedy plain controls. Then compare
the matched DSpark pair on the same prompts and confirm that the engine records
accepted proposals. For 8B thinking-off, k=7 previously failed the calibrated
greedy comparison. Check the selected card for the verified settings and scope
before treating outputs as interchangeable. [Prior correctness results](https://github.com/swiss-ai/apertus-speculative-decoding/blob/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/docs/small-drafter.md)

The 8B training corpora were regenerated with the same target in the matching
mode. The corpus audit explains which reasoning tokens received loss.
[Template and corpus audit](../dspark-template-audit.md)
