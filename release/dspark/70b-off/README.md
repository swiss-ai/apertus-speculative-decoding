---
license: apache-2.0
library_name: speculators
base_model: swiss-ai/Apertus-v1.5-70B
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

# Apertus-v1.5-70B DSpark, thinking off

This epoch-10 draft head accelerates text generation with `swiss-ai/Apertus-v1.5-70B` at revision `aeba489e0809b4d72f8fc69701af66cd545f7ec3` and `enable_thinking=false`. Apertus' chat template sets the thinking mode and Apertus verifies draft tokens. The head pairs with the target at inference time. [Target model](https://huggingface.co/swiss-ai/Apertus-v1.5-70B)

## Run with vLLM

The Swiss AI engine used in the benchmarks was **vLLM `0.23.1rc1.dev1029+ga601a9d99`**, with the Apertus DSpark source overlays. The command uses TP4 and k=3. The recipe applies the overlays to the pinned Swiss AI base image. [Runtime source and build](https://github.com/swiss-ai/apertus-speculative-decoding/tree/4182ce59f1f2c5ccd5c1e03e613fbdb4a3c86f8d/serving/release)

Accept the access terms for both Hugging Face repositories and log in with `hf auth login`. The launcher was tested on four GH200 GPUs on one node. The commands below require NVIDIA Docker support. The drafter snapshot includes the Dockerfile, launcher and source overlays.

```bash
TARGET_SNAPSHOT="$PWD/models/apertus-v1.5-70b"
DRAFTER_SNAPSHOT="$PWD/models/70b-off"
hf download swiss-ai/Apertus-v1.5-70B --revision aeba489e0809b4d72f8fc69701af66cd545f7ec3 \
  --local-dir "$TARGET_SNAPSHOT"
hf download swiss-ai/Apertus-v1.5-70B-DSpark-thinking-off --local-dir "$DRAFTER_SNAPSHOT"
docker build -f "$DRAFTER_SNAPSHOT/serving/release/Dockerfile" \
  -t apertus-dspark-vllm "$DRAFTER_SNAPSHOT"
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$TARGET_SNAPSHOT:/models/target:ro" \
  -v "$DRAFTER_SNAPSHOT:/models/drafter:ro" \
  apertus-dspark-vllm serve-dspark 70b-off /models/target /models/drafter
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

The card launcher used the frozen project-store head on the pinned engine. With TP4/k=3, all 16 DSpark math and code requests completed at C=8 with a 384-token cap. It accepted 2,660 of 2,964 proposals in 988 steps, averaging 3.692 tokens per step including the target token. The bundled Dockerfile built on ARM64 with Podman, and its installed launcher and patches were verified. The private Hub download and serving check from those downloaded bytes remain pending. [ARM64 build receipt](https://github.com/swiss-ai/apertus-speculative-decoding/tree/c0ccd3f233e118e3b898f77b3035db5702420de3/results/release/dspark/portable-build-4083959) [Card launcher smoke and raw cells](https://github.com/swiss-ai/apertus-speculative-decoding/tree/a11589aac58dbf564898b3efa0adeaa673c89b8a/results/release/dspark/vllm/card-70b-4083439)

## Evaluation

The December 1 run used one GH200 node and one deployment per arm (plain, k=3 and k=7). It covered 28 text task slices with eight prompts per slice at C=1 (one pass) and C=32 (four passes), with greedy decoding and thinking off. Overall speedup is the geometric mean of the same-prompt output-token throughput ratios across slices. [Benchmark results and artifacts](https://github.com/swiss-ai/apertus-speculative-decoding/tree/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/task-speed) · [Matched 8B and 70B comparison](https://github.com/swiss-ai/apertus-speculative-decoding/blob/5620595510bd2c9398c391bdd491ef8a05a1dd31/results/70b/task-speed/report-20261201/70b-vs-8b-same-prompts.md)

| Setting | Overall speedup | In-distribution speedup |
| --- | ---: | ---: |
| C=1, k=7 | **2.13×** | 4.11× |
| C=32, k=3 | **1.47×** | 2.13× |

Serving acceptance at k=7 was **3.05 tokens/step**, including the target token, pooled across the two loads. The trainer's held-out expected acceptance length was **5.13**.

## Training

The trainer used prompts from the pinned Open-PerfectBlend dataset. Apertus-v1.5-70B regenerated the assistant replies in thinking-off mode. Preparation used 8,192-token rows and preserved the 8B validation IDs wherever the matching 70B rows were available. Original assistant answers were replaced. [Open-PerfectBlend revision](https://huggingface.co/datasets/mlabonne/open-perfectblend/tree/af60f3c18201652a83a93f46fcfee1b646ba3df7)

Faruk Zahiragić trained the 70B head on 16 Beverin MI300 nodes and ran the serving evaluation. The ten-epoch run `opb-thinkoff-16n-alps-10epoch-20261107T134658Z` used **24,191 allocated GPU-hours** over 46 Slurm deployments, including interruptions and resumes inside the run. Earlier one- and two-epoch attempts, corpus generation, export and serving are outside the total. The trainer used 32 ranks, 8,192 tokens per rank, up to 512 anchors per sequence and Muon at 6e-4. The December 1 export is global step 81,795. [Source training and export artifacts](https://github.com/swiss-ai/apertus-speculative-decoding/tree/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/task-speed/export-e10) · [Release provenance](PROVENANCE.md) · [Compute ledger](https://github.com/swiss-ai/apertus-speculative-decoding/blob/57091f5ba791245aa11286e1f375db9ab776dd3e/docs/release/dspark-70b-training-accounting.csv)

The drafter uses a five-layer Qwen3-style backbone, verifier layers 1, 20, 39, 58, 77, a rank-256 Markov head, and a confidence head. The block size is eight, with one anchor and up to seven proposed tokens. The input vocabulary has 266,752 entries and the draft output vocabulary has 131,072. Training used Speculators at `7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00`, plus the recorded patch.

## Limitations

- Eight prompts per slice and one deployment per arm limit precision. At C=32, the chat slice ran at 0.95× plain with k=3 and 0.81× with k=7.
- On six greedy prompts, plain and DSpark each reproduced all six of their own outputs. Three of six matched across arms on both comparisons. The largest output-length difference was 128 tokens. The job timed out during the second plain deployment and yielded no restart controls. [Greedy comparisons](https://github.com/swiss-ai/apertus-speculative-decoding/tree/a11589aac58dbf564898b3efa0adeaa673c89b8a/results/release/dspark/vllm/card-70b-4083439/same-deployment-correctness)
- The serving results cover greedy, thinking-off text requests at TP4. Sampling with this head remains unqualified.

## Provenance

| File or setting | Value |
| --- | --- |
| `model.safetensors` SHA-256 | `a7ce255505d6fe976212f5ea4189ebc61c0bf28ef3598357c5dfb23afb01e04e` |
| `config.json` SHA-256 | `962fe2e28df9cfc38b4f1947c3cf8eb5eb18341cb1d0ad65084b41511bd3ffeb` |
| Serving checkpoint manifest SHA-256 | `b3107c84eb21490e4435bac198dedce545ae026b9738da6238dede9652c7a297` |
| Swiss AI vLLM base image | `ghcr.io/swiss-ai/vllm_apertus_1.5_release@sha256:634973c5d8a2bd542ae9f7b95bf7a271858a842cdc873b2214671079dd9c1ea9` |

## Legal aspects

The model is distributed under the Apache License 2.0 with the Apertus v1.5 Acceptable Use Policy (AUP). Hugging Face access uses the same assent and contact data fields as the target. See the Apertus v1.5 privacy policy for how repository access information is used. [License](LICENSE.txt) · [Acceptable Use Policy](https://github.com/swiss-ai/apertus-legal/blob/main/apertus_1.5/USAGE_POLICY.pdf) · [Privacy policy](https://github.com/swiss-ai/apertus-legal/blob/main/apertus_1.5/PRIVACY_POLICY.pdf)

## Citation and contact

If you use this head, cite the Apertus 1.5 technical report and identify this checkpoint and revision in your report. [Apertus 1.5 technical report](https://arxiv.org/abs/2610.15542)

Drafter training by Faruk Zahiragić. Serving evaluation by Faruk Zahiragić. For release questions, contact llm-requests@swiss-ai.org. [Apertus contact](https://apertus-ai.org/contact/)
