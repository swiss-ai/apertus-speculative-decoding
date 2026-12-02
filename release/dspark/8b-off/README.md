---
license: apache-2.0
library_name: speculators
base_model: swiss-ai/Apertus-v1.5-8B
datasets:
  - mlabonne/open-perfectblend
tags:
  - speculative-decoding
  - dspark
  - draft-model
  - apertus
gated: auto
extra_gated_prompt: >-
  By clicking "Agree" I confirm I have read and agree to the Apache 2․0 license and the Acceptable Use Policy (AUP), available at: https://github.com/swiss-ai/apertus-legal/blob/main/apertus_1.5/USAGE_POLICY.pdf.


  By clicking "Agree" you accept to share your contact information (email and username) with the repository authors. The Apertus v1․5 privacy policy relating to the use of your contact information is available at https://github.com/swiss-ai/apertus-legal/blob/main/apertus_1.5/PRIVACY_POLICY.pdf.
extra_gated_fields:
  Company: text
  Institutional email: text
  I agree with the Apache 2․0 license and the AUP, and the Apertus v1․5 privacy policy: checkbox
extra_gated_button_content: Agree and send request to access repository
---

# Apertus-v1.5-8B DSpark, thinking off

This epoch-10 draft head accelerates text generation with `swiss-ai/Apertus-v1.5-8B` at revision `a411d838600baf0e3635a3daf66fb7c55fc97bb6` and `enable_thinking=false`. Apertus' chat template sets the thinking mode and Apertus verifies draft tokens. The head pairs with the target at inference time. [Target model](https://huggingface.co/swiss-ai/Apertus-v1.5-8B)

## Run with vLLM

The Swiss AI engine used in the benchmarks was **vLLM `0.23.1rc1.dev1029+ga601a9d99`**, with the Apertus DSpark source overlays. The command uses TP1 and k=3. The recipe applies the overlays to the pinned Swiss AI base image. [Runtime source and build](https://github.com/swiss-ai/apertus-speculative-decoding/tree/4182ce59f1f2c5ccd5c1e03e613fbdb4a3c86f8d/serving/release)

Accept the access terms for both Hugging Face repositories and log in with `hf auth login`. The launcher was tested on one GH200. The commands below require NVIDIA Docker support. The drafter snapshot includes the Dockerfile, launcher and source overlays.

```bash
TARGET_SNAPSHOT="$PWD/models/apertus-v1.5-8b"
DRAFTER_SNAPSHOT="$PWD/models/8b-off"
hf download swiss-ai/Apertus-v1.5-8B --revision a411d838600baf0e3635a3daf66fb7c55fc97bb6 \
  --local-dir "$TARGET_SNAPSHOT"
hf download swiss-ai/Apertus-v1.5-8B-DSpark-thinking-off --local-dir "$DRAFTER_SNAPSHOT"
docker build -f "$DRAFTER_SNAPSHOT/serving/release/Dockerfile" \
  -t apertus-dspark-vllm "$DRAFTER_SNAPSHOT"
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$TARGET_SNAPSHOT:/models/target:ro" \
  -v "$DRAFTER_SNAPSHOT:/models/drafter:ro" \
  apertus-dspark-vllm serve-dspark 8b-off /models/target /models/drafter
```

Set `enable_thinking` on the request to the target.

```bash
curl -fsS http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "apertus-dspark",
    "messages": [{"role": "user", "content": "What is 17 times 24? Give the answer in one sentence."}],
    "temperature": 0,
    "max_tokens": 1024,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

The card launcher passed on the pinned engine with the frozen project-store checkpoint. All 64 math and code requests succeeded at C=8 with a 384-token cap. The engine accepted 13,706 draft tokens, averaging 3.752 tokens per step including the target token. The bundled Dockerfile built on ARM64 with Podman, and its installed launcher and patches were verified. The private Hub download and serving check from those downloaded bytes remain pending. [ARM64 build receipt](https://github.com/swiss-ai/apertus-speculative-decoding/tree/c0ccd3f233e118e3b898f77b3035db5702420de3/results/release/dspark/portable-build-4083959) [Card launcher smoke](https://github.com/swiss-ai/apertus-speculative-decoding/tree/6af776802e830a7c9fed9c7b099bdb45850e4230/results/release/dspark/vllm/card-8b-4083463) · [Repeated greedy comparisons](https://github.com/swiss-ai/apertus-speculative-decoding/tree/ac9c64a44f3d167aa6e8229f37859eb429305fcd/results/release/dspark/vllm/reference-8b-4083376)

## Evaluation

The controlled November 22 sweep used 28 text task slices, with 32 prompts per slice, four same-GPU blocks, greedy decoding and natural EOS within the source output caps. Speedup is output tokens/s relative to plain serving on matched prompts. Overall and group speedups are geometric means over slices. [Controlled report](https://github.com/swiss-ai/apertus-speculative-decoding/blob/8a58d3625d5e3d36070e2328d015b2c52759b24a/results/8b/k-headline/report-20261122/REPORT.md) · [Measurement and runtime artifacts](https://github.com/swiss-ai/apertus-speculative-decoding/tree/8a58d3625d5e3d36070e2328d015b2c52759b24a/results/8b/k-headline/controlled-20261122T172956Z)

| Setting | Overall | In distribution | Non-English |
| --- | ---: | ---: | ---: |
| C=1, k=7 | **2.01×** | **4.01×** | 1.32× |
| C=32, k=3 | **1.47×** | 2.12× | 1.22× |
| C=128, k=3 | **1.03×** | 1.36× | **0.84×** |

The deployment kept k=3 because it had the highest overall throughput at C=32 and C=128. At C=128, k=5 and k=7 fell to 0.90× and 0.79× overall. The separate November 29 live check on 15 of the task slices showed the same pattern. At C=128, k=3 reached 1.06× overall and k=7 reached 0.83×. [Live check](https://github.com/swiss-ai/apertus-speculative-decoding/blob/8a58d3625d5e3d36070e2328d015b2c52759b24a/results/8b/k-headline/report-live-20261129/REPORT.md)

Either 8B head produced accepted proposals in both thinking modes on a separate 64-prompt math and code probe at C=8 and k=7. With thinking off and a 384-token cap, this head averaged 6.675 tokens per verification step versus 6.410 for the thinking-on head, including the target token. [Matched and crossed acceptance probes](https://github.com/swiss-ai/apertus-speculative-decoding/blob/ac9c64a44f3d167aa6e8229f37859eb429305fcd/results/release/dspark/vllm/reference-8b-4083376/README.md#accepted-proposals)

The October sampling sweep also exercised this head on seeded requests. On Arena at C=64/k=3, the default sampler reached 1.46× plain throughput. The sweep measured timing and acceptance. Sampled answer quality and distributional equivalence remain unmeasured. [Sampling settings, results and raw measurements](https://github.com/swiss-ai/apertus-speculative-decoding/blob/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/docs/sampling-final-8b.md)

## Training

Yu Zhu trained separate thinking-off and thinking-on heads to test whether specializing a drafter by thinking mode improves acceptance over using one drafter in both modes.

The trainer used prompts from the pinned Open-PerfectBlend dataset. The target regenerated each assistant reply with thinking off, temperature 0.7, top-p 0.8, top-k 20 and a 4,096-token generation cap. The pretokenized rows keep assistant completion tokens under the loss mask and clip to 8,192 tokens. The prepared rows use a 90/10 train/validation split. Original assistant answers were replaced. [Open-PerfectBlend revision](https://huggingface.co/datasets/mlabonne/open-perfectblend/tree/af60f3c18201652a83a93f46fcfee1b646ba3df7)

Four trainer ranks and four hidden-state extraction workers ran on two GH200 nodes. The trainer packed 16,384 tokens per rank with up to 1,024 anchors per packed sequence. Muon used a learning rate of 3e-4, with AdamW for non-matrix parameters. The October 4 epoch-10 checkpoint is global step 249,408. The trainer's held-out expected acceptance length was 5.94. Zhu reported approximately **725 allocated GPU-hours** on Daint across regeneration, preparation and training, including charged failed or stalled jobs. [Training command](train_command.txt) · [Training config](run.yaml) · [Held-out metrics](val_metrics.json) · [Release provenance](PROVENANCE.md)

The 1.72B-parameter BF16 drafter uses the target's token embedding and output head. It has a five-layer Qwen3-style backbone, verifier layers 1, 8, 15, 22, 29, a rank-256 Markov head, and a confidence head. The block size is eight, with one anchor and up to seven proposed tokens. The input vocabulary has 266,752 entries and the draft output vocabulary has 131,072. Training used Speculators at `7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00`, plus the recorded patch.

## Limitations

- At high concurrency, rejected drafts can offset the gains. Non-English and chat slices can run slower than plain serving.
- On six greedy prompts capped at 384 tokens, k=3 matched all six plain outputs in four comparisons. At k=7, four of six matched on one GPU placement and two of six on the other. In a follow-up trace, all four first differences involved the two highest-ranked tokens, with an exact reported tie on one side each time. Plain serving also changed its choice on those prompts across a restart. The trace leaves the kernel responsible unresolved. [Greedy comparisons](https://github.com/swiss-ai/apertus-speculative-decoding/tree/ac9c64a44f3d167aa6e8229f37859eb429305fcd/results/release/dspark/vllm/reference-8b-4083376) · [First-token trace](https://github.com/swiss-ai/apertus-speculative-decoding/tree/a11589aac58dbf564898b3efa0adeaa673c89b8a/results/release/dspark/vllm/trace-8b-4083543)
- The serving measurements cover text requests and the pinned target. Compare greedy outputs and acceptance against plain serving for your workload before relying on exact output equality.

## Provenance

| File or setting | Value |
| --- | --- |
| `model.safetensors` SHA-256 | `002d1167be0cd49f0e3ecb04bb0978552936f04567d0ab7c7f5f2180b03eb56a` |
| `config.json` SHA-256 | `7da65275c084673689a3afd1c36f4f131c9aa64f6959caf53ff95c1d733b3498` |
| Serving checkpoint manifest SHA-256 | `6b11d196606b1fad792247a2bcd9fe0255ea8bed2bb5463fd88a09092a394315` |
| Swiss AI vLLM base image | `ghcr.io/swiss-ai/vllm_apertus_1.5_release@sha256:634973c5d8a2bd542ae9f7b95bf7a271858a842cdc873b2214671079dd9c1ea9` |

## Legal aspects

The model is distributed under the Apache License 2.0 with the Apertus v1.5 Acceptable Use Policy (AUP). Hugging Face access uses the same assent and contact data fields as the target. See the Apertus v1.5 privacy policy for how repository access information is used. [License](LICENSE.txt) · [Acceptable Use Policy](https://github.com/swiss-ai/apertus-legal/blob/main/apertus_1.5/USAGE_POLICY.pdf) · [Privacy policy](https://github.com/swiss-ai/apertus-legal/blob/main/apertus_1.5/PRIVACY_POLICY.pdf)

## Citation and contact

If you use this head, cite the Apertus 1.5 technical report and identify this checkpoint and revision in your report. [Apertus 1.5 technical report](https://arxiv.org/abs/2610.15542)

Drafter training by Yu Zhu. Serving evaluation by Faruk Zahiragić. For release questions, contact llm-requests@swiss-ai.org. [Apertus contact](https://apertus-ai.org/contact/)
