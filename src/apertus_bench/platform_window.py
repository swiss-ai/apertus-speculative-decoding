"""One measurement window of a live k-grid campaign, straight to the model's Service.

The loop is the live task-speed window's (experiments/task-speed/run-live.py):
pre-warm every slice at C=1 and C=128, then for each slice and C a separate
warm-up cell, an idle engine, the measured cell and its traffic guard; a cell
with foreign traffic or failed requests moves to ``rejected/`` and reruns. On
top, it checks that the pod serves the window's mode (ConfigMap SPEC_K, the
model ID, prefix caching and memory flags in /metrics, one acceptance counter
per draft position) and that the engine process never restarts inside the
window. Cells land at ``<campaign>/block-N/<arm>/<slice>/<slice>/c<C>``.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from . import platform_kgrid as kgrid
from . import task_speed
from .client import StreamingChatClient
from .load import parse_load_sample
from .runner import CellSettings, GenerationSettings, Variant, run_cell
from .workloads import file_sha256, load_prompts


@dataclass
class WindowArgs:
    campaign_file: Path
    campaign_dir: Path
    block: int
    mode: str
    corpus: Path
    corpus_manifest: Path
    pod_json: Path
    configmap_json: Path
    base_url: str
    suite: Path
    metrics_url: str | None = None
    # The launcher's start record (mode.json, verification.json), copied by the gates.
    start_record: Path | None = None
    gpu_uuids: list[str] | None = None
    harness_revision: str | None = None
    harness_branch: str | None = None
    slices: list[str] | None = None
    concurrencies: list[int] | None = None
    retries: int = 2
    max_consecutive_rejects: int = 6
    budget_minutes: float | None = None
    metrics_interval: float = 5.0
    timeout_seconds: float = 1800.0
    idle_timeout_seconds: float = 900.0
    poll_seconds: float = 2.0
    allow_out_of_order: bool = False
    allow_unversioned: bool = False
    log: Any = field(default=print)


class Endpoint:
    """The Service's metrics and model list (no credentials: in-cluster, direct)."""

    def __init__(self, base_url: str, metrics_url: str, transport=None):
        self.base_url, self.metrics_url = base_url.rstrip("/"), metrics_url
        # runner._fetch_metrics reads ``.http.get(metrics_url)``.
        self.http = httpx.AsyncClient(timeout=30, transport=transport)

    async def metrics(self) -> str:
        response = await self.http.get(self.metrics_url)
        response.raise_for_status()
        return response.text

    async def models(self) -> dict[str, Any]:
        response = await self.http.get(f"{self.base_url}/v1/models")
        response.raise_for_status()
        return response.json()

    async def aclose(self) -> None:
        await self.http.aclose()


async def wait_idle(endpoint: Endpoint, model: str, seconds: float, poll: float) -> bool:
    """Streams a client dropped keep running in the engine; wait them out."""
    deadline = time.monotonic() + seconds
    while True:
        sample = parse_load_sample(await endpoint.metrics(), model)
        if not (sample.get("running") or 0) + (sample.get("waiting") or 0):
            return True
        if time.monotonic() > deadline:
            return False
        await asyncio.sleep(poll)


def _same_file(src: Path, dst: Path) -> None:
    """Copy a campaign-level input once; afterwards it must never change."""
    if not dst.exists():
        shutil.copy2(src, dst)
    elif file_sha256(src) != file_sha256(dst):
        raise kgrid.WindowError(f"{dst.name} differs from the one this campaign started with")


def index_window(root: Path, record: dict[str, Any]) -> None:
    """Add or replace a window in the campaign's windows.json (ordered by plan index)."""
    index = root / "windows.json"
    windows = json.loads(index.read_text()) if index.exists() else []
    windows = [w for w in windows if (w["block"], w["arm"]) != (record["block"], record["arm"])]
    windows.append(record)
    windows.sort(key=lambda w: w["index"])
    index.write_text(json.dumps(windows, indent=2) + "\n")


async def run_window(args: WindowArgs, transport=None) -> dict[str, Any]:
    campaign = kgrid.load_campaign(args.campaign_file)
    unresolved = kgrid.placeholders(campaign)
    if unresolved:
        raise kgrid.WindowError(f"campaign values still {kgrid.PLACEHOLDER}: {unresolved}")
    suite = task_speed.load_suite(args.suite)
    manifest = json.loads(args.corpus_manifest.read_text())
    digest = file_sha256(args.corpus)
    if not digest == manifest["corpus_sha256"] == campaign["corpus"]["sha256"]:
        raise kgrid.WindowError(f"corpus {digest} does not match its manifest and the campaign")
    harness = {"revision": args.harness_revision, "branch": args.harness_branch}
    if not args.harness_revision and not args.allow_unversioned:
        raise kgrid.WindowError("no harness revision (pod-window.sh stage writes REVISION)")
    root = args.campaign_dir
    plan_path = root / "campaign-plan.json"
    if not plan_path.exists():
        raise kgrid.WindowError(f"{plan_path} missing: run campaign.py plan first")
    plan = json.loads(plan_path.read_text())
    window = kgrid.plan_window(plan, args.block, args.mode)
    status = kgrid.campaign_status(root, plan, suite)
    behind = kgrid.earlier_windows_ok(status, window)
    if behind and not args.allow_out_of_order:
        raise kgrid.WindowError(f"earlier windows are not ok: {', '.join(behind)}")
    _same_file(args.suite, root / "suite.yaml")
    _same_file(args.corpus_manifest, root / "corpus-manifest.json")
    _same_file(args.campaign_file, root / "campaign.yaml")

    pod = json.loads(args.pod_json.read_text())
    configmap = json.loads(args.configmap_json.read_text())
    identity = kgrid.pod_identity(pod, campaign["platform"]["container"])
    kgrid.check_pod(identity, campaign)
    mode_configmap = kgrid.check_mode_configmap(pod, configmap, campaign)
    spec_k = kgrid.configmap_spec_k(configmap)
    if spec_k != kgrid.MODES[args.mode]:
        raise kgrid.WindowError(f"ConfigMap SPEC_K={spec_k}, window mode {args.mode}: toggle first")
    serving = kgrid.serving_identity(pod, configmap)
    models = kgrid.served_models(campaign, args.mode)
    model = models[0]
    start = None
    if args.start_record:
        start = {
            name: json.loads((args.start_record / f"{name}.json").read_text())
            for name in ("mode", "verification")
        }
        kgrid.check_start_record(start["mode"], start["verification"], args.mode, model)
    context = {"served_models": models, "mode_configmap": mode_configmap, "start_record": start}

    out = root / f"block-{args.block}" / window["arm"]
    out.mkdir(parents=True, exist_ok=True)  # resumable on the same pod
    earlier = sorted(out.glob("identity-*.json"))
    if earlier and json.loads(earlier[0].read_text())["pod_uid"] != identity["pod_uid"]:
        raise kgrid.WindowError(
            "the pod changed since this window started: campaign.py reject-window, then rerun"
        )
    endpoint = Endpoint(args.base_url, args.metrics_url or f"{args.base_url}/metrics", transport)
    try:
        return await _measure(
            args,
            campaign,
            suite,
            manifest,
            window,
            identity,
            spec_k,
            serving,
            model,
            harness,
            out,
            endpoint,
            transport,
            context,
        )
    finally:
        await endpoint.aclose()


async def _measure(
    args,
    campaign,
    suite,
    manifest,
    window,
    identity,
    spec_k,
    serving,
    model,
    harness,
    out,
    endpoint,
    transport,
    context,
) -> dict[str, Any]:
    log = args.log
    entry = kgrid.check_models(
        await endpoint.models(), context["served_models"], campaign["engine"]["max_model_len"]
    )
    engine = kgrid.check_engine(await endpoint.metrics(), model, campaign["engine"], args.mode)
    started_process = engine["process_start_time_seconds"]
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    record_identity = {
        **{k: window[k] for k in ("index", "block", "position", "mode", "arm", "spec_k")},
        **identity,
        "configmap_spec_k": spec_k,
        "mode_configmap": context["mode_configmap"],
        "start_record": context["start_record"],
        "serving_identity": serving,
        "served_model": entry,
        "served_models": context["served_models"],
        "engine_metrics": engine,
        "base_url": endpoint.base_url,
        "metrics_url": endpoint.metrics_url,
        "target": campaign["target"],
        "drafter": campaign["drafter"],
        "engine": campaign["engine"],
        "corpus_sha256": manifest["corpus_sha256"],
        "harness": harness,
        "client_host": os.uname().nodename,
        "started": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "allow_out_of_order": args.allow_out_of_order,
        "slices": args.slices,
        "concurrencies": args.concurrencies,
    }
    (out / f"identity-{run_id}.json").write_text(json.dumps(record_identity, indent=2) + "\n")
    extra = kgrid.cell_extra(
        campaign,
        window,
        identity,
        serving,
        model,
        manifest["corpus_sha256"],
        suite["name"],
        harness,
        args.gpu_uuids,
    )
    generation = GenerationSettings(**suite["generation"])
    k = kgrid.MODES[args.mode]
    variant = Variant(
        name=window["arm"], method="dspark" if k else "none", num_speculative_tokens=k or None
    )
    deadline = time.monotonic() + 60 * args.budget_minutes if args.budget_minutes else None
    labels = args.slices or [e["label"] for e in suite["slices"]]
    concurrencies = args.concurrencies or suite["concurrencies"]
    (out / "rejected").mkdir(exist_ok=True)
    stop_reason = None

    async def restarted() -> bool:
        return kgrid.process_start(await endpoint.metrics()) != started_process

    async with StreamingChatClient(
        endpoint.base_url, model, None, timeout_seconds=args.timeout_seconds
    ) as client:
        if transport is not None:
            await client.http.aclose()
            client.http = httpx.AsyncClient(transport=transport, timeout=args.timeout_seconds)
        await wait_idle(endpoint, model, args.idle_timeout_seconds, args.poll_seconds)
        prewarm = load_prompts(args.corpus, task_speed.PREWARM)
        top = max(suite["concurrencies"])
        for concurrency in (1, top):
            requests = len(prewarm) if concurrency == 1 else 2 * len(prewarm)
            summary = await run_cell(
                client,
                prewarm,
                args.corpus,
                out / task_speed.PREWARM / run_id / f"c{concurrency}",
                CellSettings(task_speed.PREWARM, concurrency, requests, 0, 1, generation),
                variant,
                None,
                model,
                extra,
            )
            if summary["requests"]["success_rate"] < 1:
                raise kgrid.WindowError(f"pre-warm failures at C={concurrency}; stop the window")
        kgrid.check_draft_length(await endpoint.metrics(), model, args.mode)
        consecutive = 0
        for label in labels:
            prompts = load_prompts(args.corpus, label)
            for concurrency in concurrencies:
                cell = out / label / label / f"c{concurrency}"
                if kgrid.cell_valid(cell):
                    continue  # measured by an earlier run of this window
                if cell.exists():  # interrupted before its guard
                    cell.rename(out / "rejected" / f"{label}-c{concurrency}-{run_id}-interrupted")
                if deadline and time.monotonic() > deadline:
                    stop_reason = "budget reached"
                    break
                ok = await _cell(
                    args,
                    client,
                    endpoint,
                    prompts,
                    label,
                    concurrency,
                    cell,
                    out,
                    suite,
                    generation,
                    variant,
                    model,
                    extra,
                    run_id,
                    k,
                )
                if await restarted():
                    raise kgrid.WindowError(
                        "the engine restarted inside the window: reject the window and rerun it"
                    )
                consecutive = 0 if ok else consecutive + 1
                if consecutive >= args.max_consecutive_rejects:
                    stop_reason = f"{consecutive} cells in a row rejected (foreign traffic?)"
                    break
            if stop_reason:
                break
    if await restarted():
        raise kgrid.WindowError("the engine restarted inside the window: reject the window")
    cells = kgrid.window_cells(out, suite)
    record = {
        **{k: window[k] for k in ("index", "block", "position", "mode", "arm", "spec_k")},
        "status": "ok" if all(c["valid"] for c in cells) else "incomplete",
        "stop_reason": stop_reason,
        "pod": identity["pod"],
        "pod_uid": identity["pod_uid"],
        "node": identity["node"],
        "image_digest": identity["image_digest"],
        "serving_identity": serving,
        "served_model": model,
        "process_start_time_seconds": started_process,
        "harness": harness,
        "started": json.loads(sorted(out.glob("identity-*.json"))[0].read_text())["started"],
        "ended": datetime.now(UTC).isoformat(),
        "valid_cells": sum(c["valid"] for c in cells),
        "rejected_attempts": len(list((out / "rejected").iterdir())),
        "cells": cells,
    }
    (out / "window.json").write_text(json.dumps(record, indent=2) + "\n")
    index_window(args.campaign_dir, {k: v for k, v in record.items() if k != "cells"})
    log(
        json.dumps({k: record[k] for k in ("block", "arm", "status", "valid_cells", "stop_reason")})
    )
    return record


async def _cell(
    args,
    client,
    endpoint,
    prompts,
    label,
    concurrency,
    cell,
    out,
    suite,
    generation,
    variant,
    model,
    extra,
    run_id,
    k,
) -> bool:
    requests = task_speed.requests_for(suite, concurrency)
    for attempt in range(1 + args.retries):
        await wait_idle(endpoint, model, args.idle_timeout_seconds, args.poll_seconds)
        # Warm up as a separate cell (C requests), then let the engine drain.
        await run_cell(
            client,
            prompts,
            args.corpus,
            out / "warmup" / label / f"c{concurrency}-{run_id}-{attempt}",
            CellSettings(label, concurrency, concurrency, 0, 1, generation),
            variant,
            None,
            model,
            extra,
            tolerate_warmup_failures=True,
        )
        await wait_idle(endpoint, model, args.idle_timeout_seconds, args.poll_seconds)
        summary = await run_cell(
            client,
            prompts,
            args.corpus,
            cell,
            CellSettings(label, concurrency, requests, 0, 1, generation),
            variant,
            endpoint.metrics_url,
            model,
            {**extra, "separate_warmup": str(concurrency)},
            metrics_interval=args.metrics_interval,
            tolerate_warmup_failures=True,
            metrics_client=endpoint,
        )
        ok, reason, detail = task_speed.traffic_guard(
            (cell / "metrics_before.prom").read_text(),
            (cell / "metrics_after.prom").read_text(),
            model,
            requests,
            summary["tokens"]["completion"],
        )
        failed = summary["requests"]["attempted"] - summary["requests"]["successful"]
        spec = summary["speculative_decoding"]
        if ok and summary["requests"]["success_rate"] < 0.99:
            ok, reason = False, f"{failed} client-side request failures"
        if ok and k and not (spec.get("enabled") and spec.get("draft_tokens", 0) > 0):
            ok, reason = False, "drafter inactive in a DSpark window"
        if ok and not k and spec.get("enabled"):
            ok, reason = False, "speculative counters in a plain window"
        (cell / "guard.json").write_text(
            json.dumps({"valid": ok, "reason": reason, **detail}, indent=2) + "\n"
        )
        args.log(
            f"block-{extra['block']}/{variant.name} {label} c{concurrency} attempt {attempt}: "
            f"{summary['tokens']['output_tokens_per_second']:.0f} tok/s "
            f"{'ok' if ok else reason}"
        )
        if ok:
            return True
        cell.rename(out / "rejected" / f"{label}-c{concurrency}-{run_id}-{attempt}")
    return False
