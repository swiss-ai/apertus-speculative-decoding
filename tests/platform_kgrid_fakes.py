"""Fakes for the platform k-grid tests: pod and ConfigMap objects, /metrics text, and an
OpenAI-compatible vLLM stand-in served through httpx.MockTransport."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import httpx
import yaml

from apertus_bench import platform_kgrid as kgrid
from apertus_bench import task_speed
from apertus_bench.platform_window import WindowArgs, run_window

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/system-70b/platform-kgrid"
CKPT = "a7ce255505d6fe976212f5ea4189ebc61c0bf28ef3598357c5dfb23afb01e04e"
MODEL = "swiss-ai/Apertus-v1.5-70B-dspark"
SECRET = "hidden prompt text"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pod(uid="u1", node="n1", digest="abc", ready=True, gpus=4, annotation=CKPT, restarts=0):
    return {
        "metadata": {
            "name": f"vllm-70b-{uid}",
            "uid": uid,
            "labels": {"app": "vllm-70b"},
            "annotations": {"apertus.swissai/checkpoint-sha256": annotation},
        },
        "spec": {
            "nodeName": node,
            "containers": [
                {
                    "name": "vllm",
                    "image": "registry/vllm:1",
                    "args": ["serve"],
                    "envFrom": [{"configMapRef": {"name": "cm"}}],
                    "resources": {"limits": {"nvidia.com/gpu": gpus}},
                }
            ],
        },
        "status": {
            "phase": "Running",
            "startTime": "2026-12-02T00:00:00Z",
            "conditions": [{"type": "Ready", "status": "True" if ready else "False"}],
            "containerStatuses": [
                {
                    "name": "vllm",
                    "image": "registry/vllm:1",
                    "imageID": f"registry/vllm@sha256:{digest}",
                    "restartCount": restarts,
                    "state": {"running": {"startedAt": "2026-12-02T00:01:00Z"}},
                }
            ],
        },
    }


def configmap(spec_k="3", **data):
    return {
        "metadata": {"name": "cm"},
        "data": {"SPEC_K": spec_k, "launch.sh": "vllm serve", **data},
    }


def campaign_values(**overrides):
    """The frozen campaign.yaml with its placeholders filled for tests."""
    values = yaml.safe_load((HERE / "campaign.yaml").read_text().replace(kgrid.PLACEHOLDER, "x"))
    values["served_model_name"] = MODEL
    values["platform"]["pin_node"] = "n1"
    values.update(overrides)
    return values


def metrics(k=0, prefix="False", memory="0.8", start=1000.0, success=0, generated=0, running=0):
    labels = f'engine="0",model_name="{MODEL}"'
    lines = [
        "# TYPE process_start_time_seconds gauge",
        f"process_start_time_seconds {start}",
        "# TYPE vllm:num_requests_running gauge",
        f"vllm:num_requests_running{{{labels}}} {running}",
        "# TYPE vllm:num_requests_waiting gauge",
        f"vllm:num_requests_waiting{{{labels}}} 0",
        "# TYPE vllm:request_success_total counter",
        f'vllm:request_success_total{{engine="0",finished_reason="stop",model_name="{MODEL}"}} '
        f"{success}",
        "# TYPE vllm:generation_tokens_total counter",
        f"vllm:generation_tokens_total{{{labels}}} {generated}",
        # As in vLLM, the cache config carries no model label.
        "# TYPE vllm:cache_config_info gauge",
        f'vllm:cache_config_info{{block_size="16",enable_prefix_caching="{prefix}",engine="0",'
        f'gpu_memory_utilization="{memory}",kv_cache_size_tokens="100000",'
        'num_gpu_blocks="6250"} 1.0',
    ]
    if k:
        lines += [
            "# TYPE vllm:spec_decode_num_drafts_total counter",
            f"vllm:spec_decode_num_drafts_total{{{labels}}} {2 * success}",
            "# TYPE vllm:spec_decode_num_draft_tokens_total counter",
            f"vllm:spec_decode_num_draft_tokens_total{{{labels}}} {2 * k * success}",
            "# TYPE vllm:spec_decode_num_accepted_tokens_total counter",
            f"vllm:spec_decode_num_accepted_tokens_total{{{labels}}} {3 * success}",
            "# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter",
            *(
                f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{{labels},position="{p}"}} '
                f"{success if p < 2 else 0}"
                for p in range(k)
            ),
        ]
    return "\n".join(lines) + "\n"


class FakeEngine:
    """/v1/models, /metrics and streaming chat; every request yields 5 tokens in 2 drafts."""

    def __init__(self, k: int, start: float = 1000.0):
        self.k, self.start = k, start
        self.success = self.generated = self.chats = 0
        self.foreign_at: set[int] = set()  # chat numbers after which others' requests land
        self.restart_at: int | None = None

    def metrics(self) -> str:
        return metrics(k=self.k, start=self.start, success=self.success, generated=self.generated)

    def chat(self, payload: dict) -> bytes:
        assert payload["model"] == MODEL and payload["stream"] is True
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        self.chats += 1
        self.success += 1
        self.generated += 5
        if self.chats in self.foreign_at:  # another user's long request finished meanwhile
            self.success += 1
            self.generated += 400
        if self.restart_at == self.chats:
            self.start += 60
        events = [
            {"choices": [{"delta": {"content": "x"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "yz"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 5}},
        ]
        return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": MODEL, "max_model_len": 32768}]})
        if request.url.path == "/metrics":
            return httpx.Response(200, text=self.metrics())
        if request.url.path == "/v1/chat/completions":
            body = self.chat(json.loads(request.content))
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
        return httpx.Response(404)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


def tiny_campaign(tmp_path: Path):
    """Two slices of two prompts at C=1/2, one block: corpus, campaign dir with its plan."""
    rows = []
    for label in ("a", "b"):
        for i in range(2):
            rows.append(
                {
                    "id": f"{label}-{i}",
                    "workload": label,
                    "max_tokens": 8,
                    "messages": [{"role": "user", "content": SECRET}],
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            )
        rows.append({**rows[-1], "id": f"prewarm-{label}", "workload": task_speed.PREWARM})
    corpus = tmp_path / "corpus" / "corpus.jsonl"
    corpus.parent.mkdir()
    corpus.write_text("".join(json.dumps(r) + "\n" for r in rows))
    digest = hashlib.sha256(corpus.read_bytes()).hexdigest()
    (corpus.parent / "corpus-manifest.json").write_text(json.dumps({"corpus_sha256": digest}))
    suite = {
        "name": "tiny",
        "seed": "s",
        "prompts_per_slice": 2,
        "concurrencies": [1, 2],
        "min_requests": 2,
        "requests_per_slot": 1,
        "generation": {"temperature": 0, "top_p": 1, "seed": 1},
        "chat_template_kwargs": {"enable_thinking": False},
        "sources": {"src": {"file": "x.jsonl", "sha256": "0" * 64}},
        "slices": [
            {"label": "a", "class": "id", "source": "src", "workload": "a"},
            {"label": "b", "class": "ood-language", "source": "src", "workload": "b"},
        ],
    }
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(suite))
    values = campaign_values(blocks=1)
    values["corpus"]["sha256"] = digest
    (tmp_path / "campaign.yaml").write_text(yaml.safe_dump(values))
    root = tmp_path / "live" / "tiny-campaign"
    root.mkdir(parents=True)
    plan = kgrid.make_plan(values, "k3")
    (root / "campaign-plan.json").write_text(json.dumps(plan))
    return corpus, root, plan


def window_args(tmp_path, corpus, root, block, mode, pod_object, configmap_object, **extra):
    (tmp_path / f"pod-{mode}.json").write_text(json.dumps(pod_object))
    (tmp_path / f"cm-{mode}.json").write_text(json.dumps(configmap_object))
    return WindowArgs(
        campaign_file=tmp_path / "campaign.yaml",
        campaign_dir=root,
        block=block,
        mode=mode,
        corpus=corpus,
        corpus_manifest=corpus.parent / "corpus-manifest.json",
        pod_json=tmp_path / f"pod-{mode}.json",
        configmap_json=tmp_path / f"cm-{mode}.json",
        base_url="http://vllm-70b.ns.svc:8080",
        suite=tmp_path / "suite.yaml",
        harness_revision="r" * 40,
        harness_branch="eval/test",
        metrics_interval=0.01,
        poll_seconds=0.01,
        log=lambda line: None,
        gpu_uuids=["GPU-1", "GPU-2", "GPU-3", "GPU-4"],
        **extra,
    )


async def run_block(tmp_path, corpus, root, plan, foreign: dict[str, set[int]] | None = None):
    """Every planned window of the tiny campaign, in plan order, each on its own pod."""
    records = []
    for window in plan["windows"]:
        mode, k = window["mode"], kgrid.MODES[window["mode"]]
        engine = FakeEngine(k)
        engine.foreign_at = (foreign or {}).get(mode, set())
        args = window_args(
            tmp_path, corpus, root, window["block"], mode, pod(uid=f"u-{mode}"), configmap(str(k))
        )
        records.append(await run_window(args, transport=engine.transport()))
    return records
