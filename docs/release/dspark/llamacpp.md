# Experimental local serving with llama.cpp

Use the Apertus workshop port for **8B thinking off, text only**. Its pinned llama.cpp is `442b0444168a0f72788b40a16c8289bd1eb217f5`. The 70B and 8B thinking-on heads have no qualified local GGUF pair in this release.

## Run the workshop build

Use a fresh workshop checkout so the setup script can reset its vendor directory. The source build needs Git, CMake, a C/C++ compiler and Node.js 24 with npm. Use a machine with about 38 GB of free disk space for the target download and conversion, then copy the two Q4_0 files to the laptop for inference. Export `HF_TOKEN` from an account with access to the gated target and set `HEAD_DIR` to the path of the verified 8B thinking-off safetensors snapshot. The target conversion uses revision `0be762a6a58dad2a3b3f71b2e0f46d34339fa836`. Hub object IDs match the training target at `a411d838600baf0e3635a3daf66fb7c55fc97bb6` for all six safetensors, model index, configs, tokenizer and chat template. [Workshop input and output hashes](https://github.com/FarukZahiragic/apertus-local/blob/4f77e81f02a104af94359ddccdd913e8ff0d6170/docs/IO.md) · [Frozen drafter file hashes](../../../release/dspark/checkpoints.json)

```bash
git clone https://github.com/FarukZahiragic/apertus-local.git
cd apertus-local
git checkout --detach 4f77e81f02a104af94359ddccdd913e8ff0d6170
scripts/setup_llamacpp.sh
scripts/convert_quantize.sh Q4_0
# Point HEAD_DIR to the verified snapshot in a directory named
# Apertus-v1.5-8B-DSpark-e10-thinking-off to reproduce the GGUF hashes below.
scripts/convert_draft.sh --head dspark --hf-dir "$HEAD_DIR" Q4_0
MODEL="$PWD/models/apertus-v1.5-8b-Q4_0.gguf" \
DRAFT="$PWD/models/apertus-v1.5-8b-dspark-e10-Q4_0.gguf" \
HOST=127.0.0.1 SPEC_TYPE=draft-dspark BACKEND=cpu THREADS=4 THINKING=0 MULTIMODAL=0 \
K=3 CTX=512 LOAD_MODE=mmap \
scripts/serve_spec.sh -- --no-warmup --no-cache-prompt --cache-ram 0 -b 128 -ub 128 \
  --no-repack --fit off --ctx-checkpoints 0
```

The server binds to localhost and exposes the OpenAI-compatible chat API. In the workshop's F16 check, the first draft matched the reference top three tokens on each of eight slots. The historical four-vCPU VM benchmark measured 5.81 to 7.11 generated tokens/s (1.22×) at k=3 with a Q4_K_M target and a Q4_0 draft. [Reference checks](https://github.com/FarukZahiragic/apertus-local/blob/4f77e81f02a104af94359ddccdd913e8ff0d6170/docs/ARCHITECTURE.md#speculative-decoding-dspark-and-eagle-31-experimental) · [Benchmark runs](https://github.com/FarukZahiragic/apertus-local/blob/4f77e81f02a104af94359ddccdd913e8ff0d6170/benchmarks/results.md)

On a four-core i5-1135G7 laptop, the 512-token context run completed all 18 requests across DSpark and two independently launched plain controls. With Q4_0 for both models, DSpark at k=3 matched the returned text and token count of each plain control on all six greedy prompts and accepted 207 of 351 proposals (59.0%). The check used a 64-token output cap and compared text hashes and counts. DSpark generated 3.70 tokens/s, between the plain controls at 3.56 and 4.10 tokens/s. [December 1 laptop archive](../../../results/8b/llamacpp/release-20261201) · [Replay summary](../../../results/8b/llamacpp/release-20261201/low-memory-replay/summary.json)

## December 1 conversion check

The workshop converter reproduced both published output hashes from the frozen 8B thinking-off checkpoint. This used the training target’s tokenizer and config. The target Q4_0 checksum was also verified.

| GGUF file | SHA-256 |
|---|---|
| Target Q4_0 | `a1f9585e5e60294eea62d5540dc4b2dd15da6faa20a620e42aa1becb46fc5882` |
| Drafter F16 | `4023e2278a0de0fea57ecd72b668ae20a6bde46bf6e4bd00cefaa099821ed696` |
| Drafter Q4_0 | `a0025139277aaa3a02eebab2183d2876d10498a2e43bb9a0ccb60151c26a4318` |

### Upstream patch status

Unmodified upstream llama.cpp `e5cd6e34ba1070a3e39c49d2388d7f188ef4fe35` read the frozen drafter and target metadata and exited in `DSparkModel.prepare_tensors` with `draft_vocab_size 131072 < vocab_size 266752 but no d2t table found`. This checkpoint's draft IDs map directly onto the target’s output vocabulary. The workshop handles that identity map. To reproduce, run the following in a checkout of that upstream revision with the converter dependencies installed. [Upstream DSpark converter](https://github.com/ggml-org/llama.cpp/blob/e5cd6e34ba1070a3e39c49d2388d7f188ef4fe35/conversion/qwen.py#L1195-L1196)

```bash
python3 convert_hf_to_gguf.py "$HEAD_DIR" --target-model-dir "$TARGET_DIR" \
  --outtype f16 --outfile /tmp/apertus-dspark-upstream.gguf
```

Source review found three more differences in the converter. The Apertus tokenizer hook still calls zero-argument `super()` when invoked on a DSpark converter instance. The Qwen3 DSpark path does not emit the Llama 3 RoPE frequency tensor used by this head. Its causal-mask logic reads an explicit causal setting, while the checkpoint stores `sliding_window_non_causal=false`. The workshop port handles each in its converter patch. In the target graph, upstream Apertus also omits the per-layer input capture used by the drafter. Keep both workshop patches for this port. [Workshop converter patch](https://github.com/FarukZahiragic/apertus-local/blob/4f77e81f02a104af94359ddccdd913e8ff0d6170/patches/0002-dspark-convert-apertus-drafts.patch) · [Upstream Apertus tokenizer](https://github.com/ggml-org/llama.cpp/blob/e5cd6e34ba1070a3e39c49d2388d7f188ef4fe35/conversion/apertus.py#L52-L60) · [Upstream target graph](https://github.com/ggml-org/llama.cpp/blob/e5cd6e34ba1070a3e39c49d2388d7f188ef4fe35/src/models/apertus.cpp#L84-L94) · [Workshop layer capture](https://github.com/FarukZahiragic/apertus-local/blob/4f77e81f02a104af94359ddccdd913e8ff0d6170/patches/0001-apertus-expose-layer-inputs.patch)
