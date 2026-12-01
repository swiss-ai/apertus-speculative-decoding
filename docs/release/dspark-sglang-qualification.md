# SGLang qualification for Apertus 1.5 DSpark

The Swiss SGLang build served plain Apertus 1.5 8B at TP1 and returned
identical greedy tokens for all four repeated prompts. Its DSpark launch with
the frozen thinking-off head stopped in draft configuration before model
loading. DSpark acceleration remains unverified for all three release heads.
Stock SGLang v0.5.23 also has a target configuration blocker with its pinned
Transformers version. The Apertus wrapper in PR 32979 still lacks the
auxiliary capture interface DSpark uses.
[SGLang v0.5.23](https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90) ·
[Apertus support PR](https://github.com/sgl-project/sglang/pull/32979)

## GPU smoke and first DSpark blocker

Clariden job `4083643` ran the smoke harness at commit
`e80b3e2aedc6e0439b0a5771e0607c6172a8cc5e` with SGLang
`0.5.17.dev416+gabedd9f0c` and its bundled Transformers `5.15.0.dev0`.
The native server loaded `Apertus1p5ForConditionalGeneration` from the cached
8B model. It served all eight synthetic requests with thinking off. The
two plain passes used the same deployment, temperature zero and a 64-token
cap. Each repeat matched the corresponding first output token for token.
[Model launch image configuration](https://github.com/swiss-ai/model-launch/commit/c8d0ebae7713ca9023e304911974f96bfc17466a) ·
[Run record](../../release/dspark/sglang-smoke-4083643.json)

| Probe | Tokens per pass | Repeated plain match |
| --- | ---: | --- |
| Arithmetic | 64 | Yes |
| Python | 64 | Yes |
| Sequence | 55 | Yes |
| German translation | 8 | Yes |

The DSpark arm used the same launch settings and the frozen epoch-10
thinking-off draft. The launch reached `_resolve_speculative_algorithm_alias`
and `get_config`, then `AutoConfig.from_pretrained` raised `ValueError` with
`Should have a model_type key in its config.json.` The arm produced no
generation requests, so acceptance and greedy parity could not be measured.
The job verified both head file hashes and recorded the cached target's
config and template hashes. The frozen manifest records the target's HF
revision. This smoke used its cluster cache and did not hash target weights.
[Frozen checkpoint manifest](../../release/dspark/checkpoints.json)

To reproduce both arms on Clariden, use the recorded checkout and image.
For a plain-only check, prefix the submission with `SGLANG_PLAIN_ONLY=1`.

```bash
git worktree add -b reproduce/sglang-apertus-8b ../sglang-apertus-8b-repro \
  e80b3e2aedc6e0439b0a5771e0607c6172a8cc5e
cd ../sglang-apertus-8b-repro
image=/capstor/store/cscs/swissai/infra01/container-images/ci/pr-190/sglang_apertus_1.5-arm64.sqsh
printf '17d8843dc1cf6f04696d9bbacd5036053087b1411a0c51eebd12b3a92a95300d  %s\n' \
  "$image" | sha256sum --check --strict
sbatch -p normal --time=00:12:00 --job-name=dspark-sglang-apertus \
  tools/release/sglang-smoke.sbatch 8b-off "$image"
```

The harness checks positive acceptance and exact greedy parity for a passing
DSpark arm. This run ended with one working plain arm and one failed DSpark
arm. Slurm recorded 316 seconds on `nid006752`, charging four GH200 GPUs
(0.351 allocated GPU-hours) while the TP1 server used one GPU.

## Plain target configuration

The frozen Apertus-v1.5-8B target declares `model_type: apertus1p5` and
architecture `Apertus1p5ForConditionalGeneration`. Transformers 5.19.0
raised a `ValueError` for the target type. Loading the same config with
Transformers 5.24.1 returned `Apertus1p5Config`. The native SGLang server
also needs the Apertus wrapper in the open SGLang PR. The native wrapper
imports the classes added by the merged Transformers PR.
[Transformers Apertus 1.5 support](https://github.com/huggingface/transformers/pull/47662) ·
[Transformers v5.24.1](https://github.com/huggingface/transformers/releases/tag/v5.24.1)

```bash
target_dir=/capstor/store/cscs/swissai/infra01/hf_models/models/swiss-ai/Apertus-v1.5-8B
printf '391963f8b992c8445f68123306c8fb4aff1df62ddb5477989efd5cd2d491b686  %s\n' \
  "$target_dir/config.json" | sha256sum --check --strict
for version in 5.19.0 5.24.1; do
  HF_HUB_OFFLINE=1 uv run --no-project --with "transformers==$version" \
    python -c 'import sys; from transformers import AutoConfig; print(type(AutoConfig.from_pretrained(sys.argv[1], local_files_only=True)).__name__)' \
    "$target_dir"
done
```

## Frozen draft config

SGLang v0.5.23 pins Transformers 5.19.0 and hands the draft checkpoint to
`AutoConfig.from_pretrained` through its Hugging Face configuration parser.
The release heads use `speculators_model_type: dspark` with an empty-string
`auto_map` entry. Transformers expects a registered `model_type` or an
`AutoConfig` mapping. The following call was exercised on the byte-identical
8B thinking-off config and raised a `ValueError` that asks for a `model_type`
key. Transformers 5.24.1 raised the same error for all three frozen heads.
[SGLang's pinned dependencies](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/pyproject.toml) ·
[Configuration parser](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/utils/hf_transformers/config.py)

```bash
config_dir=release/apertus15-8b-drafters/dspark-e10-thinking-off
printf '7da65275c084673689a3afd1c36f4f131c9aa64f6959caf53ff95c1d733b3498  %s\n' \
  "$config_dir/config.json" | sha256sum --check --strict
HF_HUB_OFFLINE=1 uv run --no-project --with 'transformers==5.19.0' \
  python -c 'import sys; from transformers import AutoConfig; AutoConfig.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=True)' \
  "$config_dir"
```

## Target auxiliary capture

The DSpark verifier configures capture through
`set_dspark_layers_to_capture` or `set_dflash_layers_to_capture`.
The Apertus 1.5 wrapper inherits only the EAGLE3 capture hook. Applying PR
head `48c3138aedd79205f45753fd5707e6d0dd1cc88a` to the v0.5.23 source
and invoking the upstream capture gate against the Apertus class interface
reproduced the missing-hook error. The reproducer executes the runtime gate
and reads the model method declarations from source, without allocating model
weights.
[Apertus wrapper](https://github.com/sgl-project/sglang/blob/48c3138aedd79205f45753fd5707e6d0dd1cc88a/python/sglang/srt/models/apertus_mm.py) ·
[Capture gate](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py)

The same source check also raised the missing-hook error on GitHub's
December 1 merge snapshot for PR 32979, with that Apertus head merged into
upstream base `b34a52fcb87a0d1c1190d16e0b5b3c4f867f591f`.
[Pinned PR merge snapshot](https://github.com/sgl-project/sglang/tree/d8137cbafeb6987fba175be7cd2d5d3d13bcdf7e)

```bash
work=$(mktemp -d)
mkdir "$work/src"
curl -fsSL https://codeload.github.com/sgl-project/sglang/tar.gz/297e54fd105e974cdf401e5b4d20253a22c16f90 |
  tar -xz --strip-components=1 -C "$work/src"
gh api -H 'Accept: application/vnd.github.v3.diff' \
  'repos/sgl-project/sglang/compare/9135507c1ce66386d86db3061a7aae2f042a555f...48c3138aedd79205f45753fd5707e6d0dd1cc88a' \
  > "$work/apertus.diff"
printf '39bf920d1e38390d2ac1602a1e3bec64901bd364ed8ff160ef4f4a5397e88fed  %s\n' \
  "$work/apertus.diff" | sha256sum --check --strict
(cd "$work/src" && git apply --include='python/sglang/**' "$work/apertus.diff")
python3 tools/release/reproduce-sglang-capture.py "$work/src" \
  release/apertus15-8b-drafters/dspark-e10-thinking-off/config.json
```

The same reproducer checks SGLang's draft-length conversion. Three proposed
tokens use a four-slot verification window, and seven use eight slots. The
corresponding settings for three proposals are `--speculative-dspark-block-size 3`
and `--speculative-num-draft-tokens 4`.
[Draft-length conversion](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/speculative/dspark_components/dspark_config.py)

## Upstream image availability

The v0.5.23 ARM64 image import (`4083396`) failed on the Clariden xfer
partition because `enroot` was unavailable. The registry image digest is
`sha256:7f132b890eb6d55f6a8ded87f85e359434878d0fb7f6758582cf759ffb35b5d8`.
The v0.5.23 configuration and PR capture results above used pinned source
and dependencies outside that image.
