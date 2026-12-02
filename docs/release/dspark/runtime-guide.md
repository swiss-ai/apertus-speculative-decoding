# Run Apertus 1.5 with a DSpark drafter

The target's chat template controls thinking. Pick the draft head that matches
the target size, revision and mode, then send `chat_template_kwargs` with
`enable_thinking` on each request. The target verifies draft tokens. Acceptance
and speed depend on the request and load. Yu trained separate 8B heads to measure how much specialization helps. Both heads drafted in both modes in the 64-prompt math/code probe at C=8/k=7. With target thinking off, the off head averaged 6.675 tokens per step and the on head averaged 6.410. With target thinking on, the on head averaged 5.713 and the off head averaged 4.298. [Matched and crossed probes](https://github.com/swiss-ai/apertus-speculative-decoding/tree/ac9c64a44f3d167aa6e8229f37859eb429305fcd/results/release/dspark/vllm/reference-8b-4083376)

| Use | Model card | Starting draft length | Request setting |
| --- | --- | ---: | --- |
| Apertus 1.5 8B, general serving | [8B thinking-off](../../../release/dspark/8b-off/README.md) | 3 | `enable_thinking: false` |
| Apertus 1.5 8B, reasoning | [8B thinking-on](../../../release/dspark/8b-on/README.md) | 7 (probe only) | `enable_thinking: true` |
| Apertus 1.5 70B, TP4 | [70B thinking-off](../../../release/dspark/70b-off/README.md) | 3 | `enable_thinking: false` |

| Runtime | Apertus 1.5 target | DSpark status |
| --- | --- | --- |
| Swiss AI vLLM | 8B TP1 and 70B TP4 on GH200 | All three card launchers accepted proposals from their frozen project-store heads on `0.23.1rc1.dev1029+ga601a9d99` with the Swiss overlays. The [ARM64 Dockerfile build](https://github.com/swiss-ai/apertus-speculative-decoding/tree/c0ccd3f233e118e3b898f77b3035db5702420de3/results/release/dspark/portable-build-4083959) passed. Private Hub download and serving from the downloaded files remain pending. [8B smoke](https://github.com/swiss-ai/apertus-speculative-decoding/tree/6af776802e830a7c9fed9c7b099bdb45850e4230/results/release/dspark/vllm/card-8b-4083463) · [70B smoke](https://github.com/swiss-ai/apertus-speculative-decoding/tree/a11589aac58dbf564898b3efa0adeaa673c89b8a/results/release/dspark/vllm/card-70b-4083439) |
| Upstream vLLM | Stock v0.34.0 lacks Apertus 1.5. The pinned nightly with the Swiss model PR served the text-only target. Multimodal startup failed on vision checkpoint keys. | On the nightly plus the DSpark loader patch, 8B thinking-off k=3 accepted 1,734/2,010 proposals. The first patched launch matched plain on two of three prompts, the restart on all three. The native configuration missed the greedy agreement threshold. [GPU results and exact command](https://github.com/swiss-ai/apertus-speculative-decoding/tree/fa6b8cf04557fdb058de1c7224adea2eb7706b71/results/release/dspark/vllm/native-nightly) |
| SGLang | Swiss build `0.5.17.dev416+gabedd9f0c` served plain 8B TP1. Four repeated greedy prompts matched. | The 8B thinking-off drafter failed at startup because its config lacks `model_type`. No proposals were produced. The current upstream Apertus PR also lacks the capture hook. [Commands and reproducer](https://github.com/swiss-ai/apertus-speculative-decoding/blob/d70371f13328d282773d066f1071b390d2e9d52d/docs/release/dspark-sglang-qualification.md) |
| llama.cpp | Experimental text-only 8B workshop port | Thinking-off Q4_0, CPU, k=3. On six prompts, response text hashes and lengths matched two plain runs. DSpark accepted 207/351 proposals. Laptop throughput was 3.70 tokens/s versus 3.56 and 4.10 plain. The earlier four-vCPU VM saw about 1.2× under different settings. Stock upstream conversion stops on the split vocabulary. [Local guide and replay](https://github.com/swiss-ai/apertus-speculative-decoding/blob/82a264e2b74700808455163002e409e74cbbdbf3/docs/release/dspark/llamacpp.md) |
| Transformers | Target use is documented by Apertus | DSpark acceleration unverified for this release. [Target instructions](https://huggingface.co/swiss-ai/Apertus-v1.5-8B#transformers) |
| LM Studio | Apertus 1.5 lists compatible target GGUFs | DSpark acceleration unverified for this release. [Target quantizations](https://huggingface.co/models?other=base_model:quantized:swiss-ai/Apertus-v1.5-8B) |
| Native MLX | Community text-only 8B conversions use `mlx-lm` | DSpark acceleration unverified for this release. [Conversion and loader](https://huggingface.co/m1rkocasu/Apertus-v1.5-8B-text-MLX-8bit) |

On six greedy prompts, 8B thinking-off k=3 matched plain on all six in every comparison. At k=7 it diverged near ties between the two most likely tokens. 8B thinking-on matched one of six at both k=3 and k=7. 70B thinking-off k=3 matched three of six across arms, with six of six repeat matches within each arm. The cards link to each comparison. Seeded sampling throughput was measured separately for both 8B heads. 70B sampling and sampled output quality remain unverified. [8B sampling results](https://github.com/swiss-ai/apertus-speculative-decoding/blob/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/docs/sampling-final-8b.md)

The 8B training corpora were regenerated with the same target in the matching
mode. The corpus audit explains which reasoning tokens received loss.
[Template and corpus audit](../dspark-template-audit.md)
