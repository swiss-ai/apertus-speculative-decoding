"""Live k-grid campaign on a serving platform: plan, window identity and checks, status.

The 8B k-headline design (docs/dspark-e10-k-headline.md) on a deployed pod: every
block measures plain, k=3, k=5 and k=7 in four windows of one Deployment whose
draft length is a single ConfigMap key (``SPEC_K``, 0 = plain), toggled between
windows. A window writes the controlled run's cell layout,
``<campaign>/block-N/<arm>/<slice>/<slice>/c<C>/`` with arm ``plain`` or
``dspark-k<k>``, so the k-headline report pairs it unchanged.

This module is pure logic (no network); platform_window runs a window.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from prometheus_client.parser import text_string_to_metric_families

from . import task_speed
from .prometheus import _matches_model, parse_speculative_snapshot

# Mode -> SPEC_K of the Deployment's ConfigMap (0 = no drafter).
MODES: dict[str, int] = {"plain": 0, "k3": 3, "k5": 5, "k7": 7}
SPEC_KEY = "SPEC_K"
PLACEHOLDER = "TO-CONFIRM"
# Williams square for the four modes (row = block, column = position, entries index
# MODES): every mode runs once in every position, and every mode directly follows
# every other mode exactly once, so a drift within blocks and the carry-over from
# the preceding window are balanced over the four blocks. The consecutive windows
# of the whole sequence (also across blocks) always differ in mode, so every window
# starts on a pod freshly started by its own SPEC_K change.
WILLIAMS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
ENGINE_KEYS = (
    "enable_prefix_caching",
    "gpu_memory_utilization",
    "max_model_len",
    "max_num_batched_tokens",
    "max_num_seqs",
)
PROCESS_START = "process_start_time_seconds"
POSITION_COUNTER = "vllm:spec_decode_num_accepted_tokens_per_pos_total"


class WindowError(RuntimeError):
    """A window must not start, or must stop: the pod is not in the expected state."""


def arm_name(mode: str) -> str:
    k = MODES[mode]
    return "plain" if k == 0 else f"dspark-k{k}"


def mode_of_arm(arm: str) -> str:
    for mode in MODES:
        if arm_name(mode) == arm:
            return mode
    raise ValueError(f"unknown arm {arm!r}")


# ---------------------------------------------------------------------------
# Campaign configuration and plan


def load_campaign(path: Path) -> dict[str, Any]:
    campaign = yaml.safe_load(Path(path).read_text())
    for key in ("name", "suite", "corpus", "target", "drafter", "engine", "blocks", "platform"):
        if key not in campaign:
            raise ValueError(f"campaign misses {key!r}")
    if sorted(campaign["engine"]) != sorted(ENGINE_KEYS):
        raise ValueError(f"engine must set exactly {ENGINE_KEYS}")
    if int(campaign["target"]["tensor_parallel_size"]) < 1:
        raise ValueError("target.tensor_parallel_size must be positive")
    for key in ("checkpoint_sha256", "model_safetensors_sha256"):
        if len(str(campaign["drafter"][key])) != 64:
            raise ValueError(f"drafter.{key} must be a sha256")
    names = campaign["served_model_name"]
    if not isinstance(names, dict) or sorted(names) != sorted(MODES):
        raise ValueError(f"served_model_name must map every mode {tuple(MODES)} to its IDs")
    return campaign


def placeholders(value: Any, prefix: str = "") -> list[str]:
    """Dotted keys whose value still contains the TO-CONFIRM marker."""
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in placeholders(v, f"{prefix}{k}.")]
    if isinstance(value, str) and PLACEHOLDER in value:
        return [prefix.rstrip(".")]
    return []


def served_models(campaign: dict[str, Any], mode: str) -> list[str]:
    """The mode's advertised model IDs. The first is vLLM's metrics ``model_name`` and
    the one requests use."""
    ids = campaign["served_model_name"][mode]
    return [ids] if isinstance(ids, str) else list(ids)


def served_model(campaign: dict[str, Any], mode: str) -> str:
    return served_models(campaign, mode)[0]


def block_order(row: int) -> list[str]:
    modes = list(MODES)
    return [modes[i] for i in WILLIAMS[row % len(WILLIAMS)]]


def schedule(blocks: int, replacements: dict[int, int] | None = None) -> list[dict[str, Any]]:
    """The windows in run order. ``replacements`` maps an added block to the block it
    replaces; it repeats that block's order so the square stays balanced."""
    rows = {b: b - 1 for b in range(1, blocks + 1)}
    for new, old in (replacements or {}).items():
        if new in rows or old not in rows:
            raise ValueError(f"block {new} cannot replace block {old}")
        rows[new] = rows[old]
    windows = []
    for block, row in rows.items():
        for position, mode in enumerate(block_order(row), start=1):
            windows.append(
                {
                    "index": len(windows) + 1,
                    "block": block,
                    "position": position,
                    "mode": mode,
                    "arm": arm_name(mode),
                    "spec_k": MODES[mode],
                    **(
                        {"replaces_block": replacements[block]}
                        if block in (replacements or {})
                        else {}
                    ),
                }
            )
    return windows


def toggles(windows: list[dict[str, Any]]) -> list[dict]:
    """The Git changes of the campaign. The Deployment rests at zero replicas: the first
    window scales it up (node pin, replicas 1, its SPEC_K), every further window gets a
    freshly started pod (a SPEC_K change, or a restart if the mode repeats), and the
    campaign ends by scaling it back to zero."""
    steps, previous = [], None
    for window in windows:
        if previous is None:
            action = "scale-up"
        else:
            action = "set" if window["mode"] != previous else "restart"
        steps.append({"before_window": window["index"], "action": action, "mode": window["mode"]})
        previous = window["mode"]
    steps.append({"before_window": None, "action": "scale-down", "mode": None})
    return steps


def pod_starts(steps: list[dict]) -> int:
    return sum(step["action"] != "scale-down" for step in steps)


def make_plan(campaign: dict[str, Any], replacements=None) -> dict[str, Any]:
    windows = schedule(int(campaign["blocks"]), replacements)
    return {
        "campaign": campaign["name"],
        "design": "Williams square: each mode once per position and once after each other mode",
        "replacements": {str(k): v for k, v in (replacements or {}).items()},
        "windows": windows,
        "toggles": toggles(windows),
    }


def plan_window(plan: dict[str, Any], block: int, mode: str) -> dict[str, Any]:
    for window in plan["windows"]:
        if window["block"] == block and window["mode"] == mode:
            return window
    raise ValueError(f"block {block} mode {mode} is not in the campaign plan")


# ---------------------------------------------------------------------------
# Pod, ConfigMap and endpoint identity


def _digest(image_id: str | None) -> str | None:
    if image_id and "@sha256:" in image_id:
        return "sha256:" + image_id.split("@sha256:", 1)[1]
    return None


def pod_identity(pod: dict[str, Any], container: str) -> dict[str, Any]:
    meta, spec, status = pod["metadata"], pod["spec"], pod.get("status", {})
    statuses = {c["name"]: c for c in status.get("containerStatuses", [])}
    if container not in statuses:
        raise WindowError(f"pod {meta['name']} has no container status {container!r}")
    main = statuses[container]
    conditions = {c["type"]: c["status"] for c in status.get("conditions", [])}
    gpus = sum(
        int(c.get("resources", {}).get("limits", {}).get("nvidia.com/gpu", 0))
        for c in spec["containers"]
    )
    return {
        "pod": meta["name"],
        "pod_uid": meta["uid"],
        "node": spec.get("nodeName"),
        "phase": status.get("phase"),
        "ready": conditions.get("Ready") == "True",
        "pod_started": status.get("startTime"),
        "container_started": (main.get("state", {}).get("running") or {}).get("startedAt"),
        "restarts": {name: c.get("restartCount", 0) for name, c in sorted(statuses.items())},
        "image": main.get("image"),
        "image_id": main.get("imageID"),
        "image_digest": _digest(main.get("imageID")),
        "gpus": gpus,
        "annotations": meta.get("annotations", {}),
        "labels": meta.get("labels", {}),
    }


def configmap_spec_k(configmap: dict[str, Any], key: str = SPEC_KEY) -> int:
    data = configmap.get("data") or {}
    if key not in data:
        raise WindowError(f"ConfigMap {configmap['metadata']['name']} has no {key}")
    raw = str(data[key]).strip()
    if raw.lower() in ("", "0", "plain", "none"):
        return 0
    try:
        return int(raw)
    except ValueError as error:
        raise WindowError(f"{key}={raw!r} is not a draft length") from error


def mode_configmap_name(pod: dict[str, Any], container: str, key: str = SPEC_KEY) -> str:
    """The ConfigMap the pod reads SPEC_K from. Kustomize generates it with a name
    suffixed by its content hash, so the name changes with the mode."""
    for c in pod["spec"]["containers"]:
        if c["name"] != container:
            continue
        for env in c.get("env") or []:
            ref = (env.get("valueFrom") or {}).get("configMapKeyRef") or {}
            if env.get("name") == key and ref.get("key") == key:
                return ref["name"]
        for source in c.get("envFrom") or []:
            if "configMapRef" in source:
                return source["configMapRef"]["name"]
    raise WindowError(f"container {container!r} takes {key} from no ConfigMap")


def check_mode_configmap(
    pod: dict[str, Any], configmap: dict[str, Any], campaign: dict[str, Any]
) -> str:
    """The captured ConfigMap must be the one the pod reads SPEC_K from, and the pod
    must stay off the gateway (MESH_REGISTER=0) so no user traffic reaches it."""
    platform = campaign["platform"]
    referenced = mode_configmap_name(pod, platform["container"])
    name = configmap["metadata"]["name"]
    if name != referenced:
        raise WindowError(f"captured ConfigMap {name}, but the pod reads {referenced}")
    if not name.startswith(platform["configmap"]):
        raise WindowError(f"ConfigMap {name} is not the campaign's {platform['configmap']}")
    if platform.get("require_mesh_off"):
        mesh = str((configmap.get("data") or {}).get("MESH_REGISTER", "0")).strip()
        if mesh != "0":
            raise WindowError(f"MESH_REGISTER={mesh!r}: the pod is registered on the gateway")
    return name


def serving_identity(pod: dict[str, Any], configmap: dict[str, Any], key: str = SPEC_KEY) -> str:
    """sha256 of everything that defines the served stack except SPEC_K: container
    images (digests), commands, args, env and resources, volumes (the runtime
    ConfigMap's name carries its content hash), the apertus.swissai annotations and
    the mode ConfigMap's other keys. References to the mode ConfigMap are taken by
    role, not by its hash-suffixed name, which changes with SPEC_K. Equal across the
    four modes of a campaign by construction; any other change (image, overlay,
    engine flag, assets) changes it and the report refuses to pair."""
    mode_name = configmap["metadata"]["name"]

    def by_role(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: by_role(v) for k, v in value.items()}
        if isinstance(value, list):
            return [by_role(v) for v in value]
        return "<mode-configmap>" if value == mode_name else value

    digests = {
        c["name"]: _digest(c.get("imageID")) or c.get("image")
        for c in pod.get("status", {}).get("containerStatuses", [])
    }
    containers = [
        {
            "name": c["name"],
            "image": digests.get(c["name"]) or c.get("image"),
            "command": c.get("command"),
            "args": c.get("args"),
            "env": by_role(c.get("env")),
            "envFrom": by_role(c.get("envFrom")),
            "resources": c.get("resources"),
        }
        for c in pod["spec"]["containers"]
    ]
    # Projected volumes (service-account tokens) are named per pod.
    volumes = [v for v in pod["spec"].get("volumes") or [] if "projected" not in v]
    annotations = {
        k: v
        for k, v in (pod["metadata"].get("annotations") or {}).items()
        if k.startswith("apertus.swissai/")
    }
    data = {k: v for k, v in (configmap.get("data") or {}).items() if k != key}
    blob = json.dumps(
        {
            "containers": containers,
            "volumes": by_role(volumes),
            "annotations": annotations,
            "data": data,
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def check_pod(identity: dict[str, Any], campaign: dict[str, Any]) -> None:
    platform = campaign["platform"]
    if not identity["ready"] or identity["phase"] != "Running":
        raise WindowError(f"pod {identity['pod']} is not Running and Ready")
    pin = platform.get("pin_node")
    if pin and identity["node"] != pin:
        raise WindowError(f"pod runs on {identity['node']}, the campaign pins {pin}")
    tp = int(campaign["target"]["tensor_parallel_size"])
    if identity["gpus"] and identity["gpus"] != tp:
        raise WindowError(f"pod requests {identity['gpus']} GPUs, TP is {tp}")
    digest = platform.get("image_digest")
    if digest and identity["image_digest"] != digest:
        raise WindowError(f"pod image {identity['image_digest']}, the campaign pins {digest}")
    for option, drafter_key in (
        ("checkpoint_annotation", "checkpoint_sha256"),
        ("weights_annotation", "model_safetensors_sha256"),
    ):
        annotation = platform.get(option)
        if annotation:
            got = identity["annotations"].get(annotation)
            if got != campaign["drafter"][drafter_key]:
                raise WindowError(f"{annotation}={got}, expected the campaign's {drafter_key}")


def check_models(models: dict[str, Any], expected: list[str], max_model_len: int) -> dict[str, Any]:
    ids = [m.get("id") for m in models.get("data", [])]
    if sorted(ids) != sorted(expected):
        raise WindowError(f"/v1/models lists {ids}, expected only {expected}")
    entry = next(m for m in models["data"] if m["id"] == expected[0])
    if any(m.get("max_model_len") not in (None, max_model_len) for m in models["data"]):
        raise WindowError(f"max_model_len {entry.get('max_model_len')} != {max_model_len}")
    return entry


def check_start_record(
    mode_record: dict[str, Any], verification: dict[str, Any], mode: str, model: str
) -> None:
    """The launcher's per-start records (/logs/<pod-uid>/<start>/): every asset and
    runtime hash verified, and the mode and model ID the window expects."""
    if verification.get("passed") is not True:
        raise WindowError("the launcher's verification.json did not pass")
    k = MODES[mode]
    if mode_record.get("spec_k") != (k or None):
        raise WindowError(f"mode.json spec_k={mode_record.get('spec_k')}, window mode {mode}")
    if mode_record.get("model_id") != model:
        raise WindowError(f"mode.json model_id={mode_record.get('model_id')}, expected {model}")


def process_start(text: str) -> float | None:
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name == PROCESS_START:
                return float(sample.value)
    return None


def spec_positions(text: str, model: str) -> set[int]:
    positions = set()
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name == POSITION_COUNTER and _matches_model(sample.labels, model):
                positions.add(int(sample.labels["position"]))
    return positions


def check_engine(text: str, model: str, engine: dict[str, Any], mode: str) -> dict[str, Any]:
    """The engine flags visible in /metrics and the speculation mode."""
    info = None
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name == "vllm:cache_config_info" and _matches_model(sample.labels, model):
                info = sample.labels
    if info is None:
        raise WindowError("no vllm:cache_config_info for the served model in /metrics")
    prefix = info.get("enable_prefix_caching") == "True"
    if prefix != bool(engine["enable_prefix_caching"]):
        raise WindowError(
            f"enable_prefix_caching={prefix}, expected {engine['enable_prefix_caching']}"
        )
    memory = float(info.get("gpu_memory_utilization", "nan"))
    if not math.isclose(memory, float(engine["gpu_memory_utilization"])):
        raise WindowError(
            f"gpu_memory_utilization={memory}, expected {engine['gpu_memory_utilization']}"
        )
    k = MODES[mode]
    speculating = parse_speculative_snapshot(text, model).enabled
    if speculating != (k > 0):
        raise WindowError(
            f"mode {mode}, but speculative counters {'present' if speculating else 'absent'}"
        )
    return {
        "process_start_time_seconds": process_start(text),
        "kv_cache_size_tokens": info.get("kv_cache_size_tokens"),
        "num_gpu_blocks": info.get("num_gpu_blocks"),
        "block_size": info.get("block_size"),
        "enable_prefix_caching": prefix,
        "gpu_memory_utilization": memory,
        "spec_positions": sorted(spec_positions(text, model)),
    }


def check_draft_length(text: str, model: str, mode: str) -> None:
    """After traffic, a DSpark engine reports one acceptance counter per draft position."""
    k = MODES[mode]
    positions = spec_positions(text, model)
    if k and positions != set(range(k)):
        raise WindowError(f"mode {mode}, but the engine drafts positions {sorted(positions)}")
    if not k and positions:
        raise WindowError("plain mode, but the engine reports draft positions")


def physical_gpu(identity: dict[str, Any], gpu_uuids: list[str] | None) -> str:
    if gpu_uuids:
        return ",".join(sorted(gpu_uuids))
    return f"{identity['node']}:{identity['gpus'] or 'all'}-gpus"


def cell_extra(
    campaign: dict[str, Any],
    window: dict[str, Any],
    identity: dict[str, Any],
    serving: str,
    model: str,
    corpus_sha256: str,
    suite_name: str,
    harness: dict[str, str | None],
    gpu_uuids: list[str] | None = None,
) -> dict[str, str]:
    """Cell metadata ``extra``: the controlled run's pairing keys (source_revision,
    physical_gpu, node, target_revision, corpus_sha256, engine) plus the window's
    provenance. Values are strings, as in every other run."""
    engine, target = campaign["engine"], campaign["target"]
    k = MODES[window["mode"]]
    extra = {
        "deployment_id": f"k8s-{identity['pod_uid']}",
        "sweep_arm": window["arm"],
        "campaign": campaign["name"],
        "block": str(window["block"]),
        "position": str(window["position"]),
        "mode": window["mode"],
        "spec_k": str(k),
        "max_num_batched_tokens": str(engine["max_num_batched_tokens"]),
        "max_num_seqs": str(engine["max_num_seqs"]),
        "engine": json.dumps(engine, sort_keys=True),
        "checkpoint_sha256": campaign["drafter"]["checkpoint_sha256"],
        "model_safetensors_sha256": campaign["drafter"]["model_safetensors_sha256"],
        "target_model": target["model"],
        "target_revision": target["revision"],
        "target_tensor_parallel_size": str(target["tensor_parallel_size"]),
        # The served stack without SPEC_K (serving_identity): equal in all four modes.
        "source_revision": serving,
        "image_digest": identity["image_digest"] or str(identity["image"]),
        "physical_gpu": physical_gpu(identity, gpu_uuids),
        "node": identity["node"],
        "pod": identity["pod"],
        "pod_uid": identity["pod_uid"],
        "served_model_name": model,
        "route": "service-direct",
        "corpus_sha256": corpus_sha256,
        "suite": suite_name,
        "harness_revision": harness.get("revision") or "",
        "harness_branch": harness.get("branch") or "",
    }
    if k:
        extra["speculative_config"] = json.dumps(
            {"method": "dspark", "num_speculative_tokens": k}, sort_keys=True
        )
    return extra


# ---------------------------------------------------------------------------
# Status


def cell_valid(cell: Path) -> bool:
    guard, summary = cell / "guard.json", cell / "summary.json"
    if not (guard.exists() and summary.exists()):
        return False
    if not json.loads(guard.read_text())["valid"]:
        return False
    return json.loads(summary.read_text())["requests"]["success_rate"] >= 0.99


def window_cells(arm_dir: Path, suite: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "slice": entry["label"],
            "concurrency": c,
            "valid": cell_valid(arm_dir / entry["label"] / entry["label"] / f"c{c}"),
        }
        for entry in suite["slices"]
        for c in suite["concurrencies"]
    ]


def window_status(arm_dir: Path, suite: dict[str, Any]) -> dict[str, Any]:
    record = arm_dir / "window.json"
    if not arm_dir.exists():
        return {"status": "missing", "valid_cells": 0}
    cells = window_cells(arm_dir, suite)
    valid = sum(c["valid"] for c in cells)
    rejected = len(list((arm_dir / "rejected").glob("*"))) if (arm_dir / "rejected").exists() else 0
    written = json.loads(record.read_text()) if record.exists() else {}
    ok = written.get("status") == "ok" and valid == len(cells)
    return {
        "status": "ok" if ok else "incomplete",
        "valid_cells": valid,
        "cells": len(cells),
        "rejected_attempts": rejected,
        "pod_uid": written.get("pod_uid"),
        "node": written.get("node"),
        "started": written.get("started"),
        "ended": written.get("ended"),
    }


def campaign_status(root: Path, plan: dict[str, Any], suite: dict[str, Any]) -> dict[str, Any]:
    windows = []
    for window in plan["windows"]:
        arm_dir = root / f"block-{window['block']}" / window["arm"]
        windows.append({**window, **window_status(arm_dir, suite)})
    blocks: dict[int, list[str]] = {}
    for w in windows:
        blocks.setdefault(w["block"], []).append(w["status"])
    complete = [b for b, states in blocks.items() if all(s == "ok" for s in states)]
    pending = [w for w in windows if w["status"] != "ok"]
    return {
        "windows": windows,
        "complete_blocks": complete,
        "next": pending[0] if pending else None,
        "done": not pending,
    }


def earlier_windows_ok(status: dict[str, Any], window: dict[str, Any]) -> list[str]:
    """Windows planned before ``window`` that are not ok (the order is the design)."""
    return [
        f"block-{w['block']}/{w['arm']} ({w['status']})"
        for w in status["windows"]
        if w["index"] < window["index"] and w["status"] != "ok"
    ]


# ---------------------------------------------------------------------------
# Duration estimate


@dataclass(frozen=True)
class SliceRates:
    """One slice in one mode: mean output tokens per request and aggregate output
    tokens/s at each concurrency."""

    tokens_per_request: float
    tokens_s: dict[int, float]


def cell_seconds(rates: SliceRates, requests: int, concurrency: int) -> float:
    return requests * rates.tokens_per_request / rates.tokens_s[concurrency]


def prewarm_seconds(rates: Iterable[SliceRates]) -> float:
    """One prompt per slice at C=1, then the same prompts twice at once (C=128 burst)."""
    rates = list(rates)
    c1 = sum(r.tokens_per_request / r.tokens_s[1] for r in rates)
    top = max(rates[0].tokens_s)
    burst = 2 * len(rates) * statistics.fmean(r.tokens_per_request for r in rates)
    return c1 + burst / statistics.fmean(r.tokens_s[top] for r in rates)


def window_seconds(
    rates: dict[str, SliceRates], suite: dict[str, Any], per_cell_overhead: float = 6.0
) -> dict[str, float]:
    """Per C: the measured cells, their separate warm-up cells (C requests each) and the
    idle waits and scrapes around them; plus the pre-warm. Ignores reruns and tails."""
    by_c = {
        c: sum(
            cell_seconds(r, task_speed.requests_for(suite, c), c)
            + cell_seconds(r, c, c)
            + per_cell_overhead
            for r in rates.values()
        )
        for c in suite["concurrencies"]
    }
    return {
        **{f"c{c}": s for c, s in by_c.items()},
        "prewarm": prewarm_seconds(rates.values()),
        "total": sum(by_c.values()) + prewarm_seconds(rates.values()),
    }
