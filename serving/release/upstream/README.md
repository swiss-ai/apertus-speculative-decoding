# Apertus 1.5 DSpark upstream integration

The vLLM v0.34.0 arm64 image's installed registry has the
`ApertusForCausalLM` entry for the earlier Apertus architecture. The
`Apertus1p5ForConditionalGeneration` entry is pending in vLLM PR #50496
(`48f3b98a8b03f5a6bbacc918ef97ee904d63246b`) and Swiss AI PR #22
(`92dfc94c3177d6866634fe18581c704569e50f84`). The Transformers model PR merged
at `65c782bca338234ea3aff31d3084277b9604969f`. The source review used
vLLM main at `d6a39d197c6a127dff50cd04087513e99c27d136`.
[Model PR](https://github.com/vllm-project/vllm/pull/50496) · [Swiss AI follow-on](https://github.com/swiss-ai/vllm/pull/22) · [Transformers model](https://github.com/huggingface/transformers/pull/47662) · [vLLM v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)

The upstream arm64 OCI manifest digest was
`sha256:e40eb98263fa13418dda684147d73e8ec4a2b0e056a37e955dc189cd1b11dd16`.
The vLLM installation layer matched digest
`sha256:b9458fc62afa6597291d3d53c38a21d3d42b7794f741af11a008007e8540e1b9`.
The extracted registry matched the tagged source byte for byte at digest
`20cbb707bc35751fc9cf98ee950c898fe4cf10324afb6749c9ef2de70ed672f9`.
This checks the released image's native model roster. Its Transformers fallback
has no qualified Apertus DSpark configuration.

The first dependency to resolve when adding PR #22 to the v0.34.0 container
is its Transformers import. That image was built on November 16 with the
requirement `transformers>=5.16.1,<5.23.0`. The dependency merged the next
day and appears in v5.24.0 and v5.24.1. The PR module imports
`Apertus1p5Config` and the other Apertus 1.5 processor classes from that
dependency. The plain v0.34.0 image therefore cannot run that wrapper with its
declared package range. A focused dependency check is
`python -c 'from transformers import Apertus1p5Config'`.
[v0.34.0 requirements](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/requirements/common.txt) · [Registered Transformers classes](https://github.com/huggingface/transformers/tree/v5.24.1/src/transformers/models/apertus1p5)

The November 30 nightly at `94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1`
allows Transformers v5.24.1. Use arm64 image digest
`sha256:2ddc8e63cf5702e9d991c1e7f672d09eab99e667be19a0647f2b04586049d83a`.
The [image reconstruction job](pack-nightly.sbatch) verifies the OCI
manifest, config and arm64 architecture, then produces the squashfs
and its checksum. The [overlay preparer](prepare-nightly-overlay.sh)
adds the PR #22 module and registry entry to both arms, and applies the
DSpark loader patch only to the treatment. Both arms use the same
compiled kernels. The [nightly submitter](qualify-nightly.sbatch)
verifies the frozen assets, checks the dependency import and tests
8B thinking-off text generation at k=3 with each overlay. Both arms use
the native text decoder in `language_model_only` mode. It writes the image receipt,
source hashes, environment, logs and exit status for each arm.
The [OCI submitter](qualify-nightly-oci.sbatch) runs the same comparison
from the verified transfer archive using a private Podman store on
the compute node if squashfs packing is unavailable. Once the patched arm
records positive proposals and per-position acceptance, the job independently
restarts it and launches two plain controls on the same GPU. Each of the four
successful deployments captures the same three synthetic prompts twice.
Judge each matched speculative and plain capture using the repository's
default calibrated greedy gate and the three plain comparisons across repeats
and across the restart. Compare accepting a proposal by its position in the
three-token draft.
[Nightly requirements](https://github.com/vllm-project/vllm/blob/94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1/requirements/common.txt) · [PR module](https://github.com/swiss-ai/vllm/blob/92dfc94c3177d6866634fe18581c704569e50f84/vllm/model_executor/models/apertus_mm.py)

The native 8B thinking-off k=3 text check reproduced the unpatched loader
error. With the patch, two independent launches accepted 1,734 of 2,010
proposals. The first launch exceeded the plain-calibrated greedy limit on one
synthetic Python prompt, and the restart passed. The multimodal target loader
also hit a vision checkpoint naming mismatch in both arms. See the
[GPU results and provenance](../../../results/release/dspark/vllm/native-nightly/README.md).

| Contract | Current source | Remaining check |
| --- | --- | --- |
| Target wrapper | PR #22 returns the inner decoder from `get_language_model()`. The V2 DSpark loader still dereferences `.model`. | Accept the inner decoder directly and verify actual embedding sharing. |
| Auxiliary layers | Current main's `get_eagle_decoder` handles both wrapper shapes. The Speculators updater forwards the five taps as capture IDs and subtracts one for DSpark's decoder-layer IDs. | Verify the activated target path with the real checkpoint. Taps for 8B are 1/8/15/22/29 and for 70B are 1/20/39/58/77. |
| Vocabulary | The target embeds 266,752 IDs and its LM head samples 131,072 IDs. Main uses input vocabulary size to decide whether the DSpark drafter can share the output head and whether to allocate a token-ID mapping. | Use output vocabulary size for those two decisions and preserve the input width for embedding sharing. |
| Anchor | Main and v0.34.0 honor `sample_from_anchor: true` from all three releases, so the anchor predicts the first proposal. | Check the decoded acceptance profile with the matching target at k=3 and k=7. Seven is the established maximum for these block-8 release recipes. |

## Candidate and regression check

The [loader patch](vllm-apertus-dspark-loader.patch) applies cleanly to the
reviewed main revision and to the Swiss AI PR #22 head. It assumes the target
architecture and Transformers dependency are already available. No kernel
changes are needed to express the two loader fixes.

With a CUDA build of the agreed Apertus branch and access to the frozen model
snapshots, run the [real-checkpoint regression](check-apertus-dspark.py)
before and after applying the loader patch. The check selects the native
implementation and asserts that it generated tokens and accepted
proposals. The expected regression on the model-PR arm is a loader
failure or zero accepted proposals. The treatment qualifies this
smoke when the same frozen 8B thinking-off checkpoint records positive
draft and accepted-token counters.

```bash
python check-apertus-dspark.py "$TARGET_8B_SNAPSHOT" "$OFF_DRAFTER_SNAPSHOT" --k 3
python check-apertus-dspark.py "$TARGET_8B_SNAPSHOT" "$ON_DRAFTER_SNAPSHOT" --k 7 --thinking
python check-apertus-dspark.py "$TARGET_70B_SNAPSHOT" "$OFF_70B_DRAFTER_SNAPSHOT" --tp 4 --k 3
```

Run the calibrated greedy captures and matched acceptance probe on the same
build before recording an upstream version as qualified. The real-checkpoint
test is intended for a reviewer with checkpoint access. End-to-end upstream CI
would need fixtures that the vLLM project can download.

The [upstream regression patch](vllm-apertus-dspark-regression.patch) extends
two existing Buildkite suites. The loader test calls production
`load_dspark_model` with a real `ModelConfig` and the existing draft-loading
substitute. It checks that both forms of `get_language_model()` share the
target embedding and the target LM head when the input vocabulary has 100
rows, the draft input has 99, and both output heads have 64. The config test
checks the explicit output size and the fallback to the input size.
These checks exercise loader decisions and config parsing. The real-checkpoint
test above covers construction, decoding and accepted proposals on CUDA.

Apply the regression patch from a vLLM checkout and use the same command
before and after applying the loader patch.

```bash
git apply /path/to/vllm-apertus-dspark-regression.patch
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest --import-mode=importlib -q \
  tests/model_executor/test_qwen3_omni.py::test_dspark_shares_target_weights_by_input_and_output_vocab \
  tests/test_config.py::test_model_config_distinguishes_input_and_output_vocab
```

The pinned `94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1` x86 CPU wheel with
Transformers 5.24.1 reported `4 failed in 37.90s` before the loader patch
and `4 passed in 2.24s` after it. With the unpatched loader, dereferencing
`.model` failed for the inner decoder and the other wrapper missed the
shared LM head. The same patch applies to the reviewed main revision and
the Swiss AI PR #22 head. [Pinned CPU wheel](https://wheels.vllm.ai/94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1/cpu/vllm/)

Reference OpenAI-compatible launch after the integration lands, using the same
local snapshot paths.

```bash
spec=$(python - "$OFF_DRAFTER_SNAPSHOT" <<'PY'
import json
import sys

print(json.dumps({
    "method": "dspark",
    "model": sys.argv[1],
    "num_speculative_tokens": 3,
}))
PY
)
vllm serve "$TARGET_8B_SNAPSHOT" \
  --model-impl vllm --dtype bfloat16 --tensor-parallel-size 1 \
  --language-model-only --chat-template-content-format string --no-enable-prefix-caching \
  --speculative-config "$spec"
```

Send `chat_template_kwargs: {"enable_thinking": false}` to this endpoint.
See the [pinned runtime guide](../../../docs/release/vllm-dspark.md) for a
complete request and accepted-token counter check.
