# Serving Apertus 1.5 DSpark with vLLM

The Swiss AI recipe uses vLLM `0.23.1rc1.dev1029+ga601a9d99` and four DSpark
overlays. The Dockerfile pins the public multi-architecture base image. Its
arm64 image matches the deployed research base and the source used in the
Clariden benchmark image. Historical GPU measurements are from GH200.
[Deployment provenance](https://github.com/swiss-ai/apertus-speculative-decoding/blob/8a58d3625d5e3d36070e2328d015b2c52759b24a/results/8b/kubernetes/preparation-20261031-a/deployment-provenance.json)

| Profile | Target revision | Draft tokens | Tensor parallel size | Request `enable_thinking` |
| --- | --- | ---: | ---: | --- |
| `8b-off` | `swiss-ai/Apertus-v1.5-8B@a411d838600baf0e3635a3daf66fb7c55fc97bb6` | 3 | 1 | `false` |
| `8b-on` | `swiss-ai/Apertus-v1.5-8B@a411d838600baf0e3635a3daf66fb7c55fc97bb6` | 7 | 1 | `true` |
| `70b-off` | `swiss-ai/Apertus-v1.5-70B@aeba489e0809b4d72f8fc69701af66cd545f7ec3` | 3 | 4 | `false` |

## Build and start the server

Use a machine with NVIDIA GPUs and container GPU access. The source checkout
below includes the public runtime files. Choose the target revision above and
the exact drafter repository and revision from its release card. For gated
weights, authenticate with `hf auth login` after accepting the access terms.
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli#download-files)

```bash
git clone --depth 1 --no-checkout --filter=blob:none --branch release/dspark-three-vllm \
  https://github.com/swiss-ai/apertus-speculative-decoding.git apertus-dspark-runtime
git -C apertus-dspark-runtime sparse-checkout set serving/release serving/patches
git -C apertus-dspark-runtime fetch --depth 1 origin 4182ce59f1f2c5ccd5c1e03e613fbdb4a3c86f8d
git -C apertus-dspark-runtime checkout --detach 4182ce59f1f2c5ccd5c1e03e613fbdb4a3c86f8d
docker build -f apertus-dspark-runtime/serving/release/Dockerfile \
  -t apertus-dspark-vllm apertus-dspark-runtime
```

```bash
TARGET_ID=swiss-ai/Apertus-v1.5-8B
TARGET_REVISION=a411d838600baf0e3635a3daf66fb7c55fc97bb6
DRAFTER_ID=swiss-ai/Apertus-v1.5-8B-DSpark-thinking-off
DRAFTER_REVISION=PASTE_RELEASE_COMMIT_SHA
PROFILE=8b-off

hf download "$TARGET_ID" --revision "$TARGET_REVISION" --local-dir "$PWD/apertus-target"
hf download "$DRAFTER_ID" config.json model.safetensors \
  --revision "$DRAFTER_REVISION" --local-dir "$PWD/apertus-drafter"

docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$PWD/apertus-target:/models/target:ro" \
  -v "$PWD/apertus-drafter:/models/drafter:ro" \
  apertus-dspark-vllm serve-dspark "$PROFILE" /models/target /models/drafter
```

A local staging directory with verified `config.json` and `model.safetensors`
can also be mounted at `/models/drafter`. The launcher builds the JSON for
`--speculative-config`. For example, `8b-off` passes
`{"method":"dspark","model":"/models/drafter","num_speculative_tokens":3}`.
An explicit `DSPARK_NUM_SPECULATIVE_TOKENS` in the container environment
can select 1 through 7.

## Send a request and check drafting

Send this request with the thinking flag from the table. For the thinking-on
checkpoint, change it to `true`. Thinking is set on the target chat template.

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data '{
    "model": "apertus-dspark",
    "messages": [
      {"role": "user", "content": "List the first 20 multiples of 17 and explain the pattern."}
    ],
    "chat_template_kwargs": {"enable_thinking": false},
    "temperature": 0,
    "max_tokens": 256
  }'

curl -fsS http://127.0.0.1:8000/metrics |
  grep -E '^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total\{'
```

On a new server, positive draft and accepted-token counters confirm it used the
drafter for the request. With multiple users on the server, use isolated requests
and compare counter deltas. The serving probes calculate accepted length as
`1 + accepted_tokens / drafts`.

## Upstream status

vLLM v0.34.0 and the reviewed upstream main revision do not have
`Apertus1p5ForConditionalGeneration` in the model registry. The Apertus 1.5 model
PR and its follow-on Swiss AI PR are open. Keep the Swiss AI recipe for these
cards while the model and DSpark loader changes are being qualified.
[vLLM v0.34.0 registry](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/registry.py) · [Apertus PR](https://github.com/vllm-project/vllm/pull/50496) · [Swiss AI follow-on PR](https://github.com/swiss-ai/vllm/pull/22)

A separate October build combined vLLM v0.31.0 with the Swiss Apertus 1.5 port and DSpark loader patches. It ran the same frozen 8B thinking-off head. At C=8/k=3 on the held-out Open-PerfectBlend workload, one deployment accepted 42,936 draft tokens and averaged 3.279 tokens per step. The recipe targeted v0.31.0 APIs and used that release’s compiled kernels. [Versioned build](https://github.com/swiss-ai/apertus-speculative-decoding/tree/c26c27985/serving/images/vllm-apertus15-upstream) · [8B probe](https://github.com/swiss-ai/apertus-speculative-decoding/blob/451b6e92d81be80792342cad0451e8000864e174/results/8b/sweeps/upstream-av-a-20261015T231232Z/dspark-e10-k3/opb/opb/c8/summary.json)

The earlier calibrated 8B thinking-off k=7 check failed on two of six prompts
with exact repeated plain controls. Measured speed and accepted proposals do
not establish identical greedy output. Cluster qualification compares two
restarted deployments per arm and retains the prefix, edit-distance, and
token-count results. [Earlier gate results](https://github.com/swiss-ai/apertus-speculative-decoding/tree/2f03e07d4ddac6fd3e7c2be9bfd24a52509ac5e9/results/8b/small-drafter/recovery-20261031)

The 8B thinking-off k=3 profile passed the six-case calibrated greedy test.
The 8B thinking-on k=7 card command produced accepted proposals and matched
plain greedy output on one of six cases. Reducing thinking-on to k=3 still
matched one of six cases. A separate trace of 8B thinking-off k=7 found
four divergent cases. At the first difference in each case, both servers
ranked the same two tokens highest, and one server reported an exact tie.
[8B card launcher](../../results/release/dspark/vllm/card-8b-4083463/README.md) ·
[Greedy calibration](../../results/release/dspark/vllm/reference-8b-4083376/README.md) ·
[Thinking-on k=3](../../results/release/dspark/vllm/on-k3-8b-4083538/README.md) ·
[Thinking-off k=7 trace](../../results/release/dspark/vllm/trace-8b-4083543/README.md)

The 70B thinking-off TP4 k=3 card command completed both matching probes and
accepted 2,660 proposals. Each paired greedy run matched the plain target on
three of six cases. The plain target repeated its outputs within the same
deployment. The planned restart control timed out during initialization.
[70B card launcher and comparisons](../../results/release/dspark/vllm/card-70b-4083439/README.md)
