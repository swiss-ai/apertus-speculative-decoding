"""Stream matched closed-loop cells against one freshly started deployment."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prometheus_client.parser import text_string_to_metric_families

from .client import RequestMeasurement, StreamingChatClient
from .dspark_paired import (
    Cell,
    gsm8k_answer,
    load_corpus,
    load_matrix,
    metadata_args,
    write_json,
    write_jsonl,
)
from .load import GAUGES, MetricsSampler, parse_load_sample, summarize_load
from .prometheus import (
    POSITION_COUNTER,
    SPEC_COUNTERS,
    _matches_model,
    parse_speculative_snapshot,
    speculative_delta,
)
from .runner import GenerationSettings, _execute_requests, _git_revision, summarize
from .stats import distribution
from .workloads import Prompt, file_sha256

INNER_PREFIX = "<|inner_prefix|>"
INNER_SUFFIX = "<|inner_suffix|>"
APERTUS_MARKER = re.compile(r"<\|[a-zA-Z0-9_-]+\|>")
COUNTERS = {
    *SPEC_COUNTERS.values(),
    POSITION_COUNTER,
    *(GAUGES[key] for key in ("preemptions", "prompt_tokens", "generation_tokens")),
    "vllm:request_success_total",
}


def final_channel(measurement: RequestMeasurement, mode: str) -> str:
    content = measurement.final_output or ""
    if not measurement.reasoning_output:
        if INNER_SUFFIX in content:
            content = content.rsplit(INNER_SUFFIX, 1)[-1]
        elif INNER_PREFIX in content:
            content = content.split(INNER_PREFIX, 1)[0]
        elif mode == "on" and measurement.finish_reason == "length":
            # Models without a parser may stop before a generated suffix. A
            # truncated stream without a separator cannot prove a final answer.
            return ""
    return APERTUS_MARKER.sub("", content).strip()


def request_quality(
    measurement: RequestMeasurement, mode: str, references: dict[str, str]
) -> dict[str, Any]:
    final = final_channel(measurement, mode)
    complete = measurement.success and bool(final) and measurement.finish_reason == "stop"
    expected = references.get(measurement.prompt_id)
    number = gsm8k_answer(final) if complete and expected is not None else None
    return {
        "final_present": bool(final),
        "completed_final_answer": complete,
        "truncated": measurement.finish_reason == "length",
        "gsm8k_answer_extracted": number is not None if expected is not None else None,
        "gsm8k_correct": number == expected if expected is not None else None,
    }


def request_artifact(measurement: RequestMeasurement) -> dict[str, Any]:
    error = measurement.error
    if error is not None and ": " in error:
        # The HTTP response body may echo the current prompt.
        error = error.partition(": ")[0]
    return replace(
        measurement, output=None, reasoning_output=None, final_output=None, error=error
    ).to_dict()


def quality_summary(rows: list[dict], has_math: bool) -> dict[str, Any]:
    counts = {
        key: sum(row[key] is True for row in rows)
        for key in ("final_present", "completed_final_answer", "truncated")
    }
    correct = sum(row["gsm8k_correct"] is True for row in rows) if has_math else None
    return {
        "counts": {
            **counts,
            "gsm8k_correct": correct,
            "gsm8k_answer_extracted": (
                sum(row["gsm8k_answer_extracted"] is True for row in rows) if has_math else None
            ),
        },
        "final_present_rate": counts["final_present"] / len(rows),
        "completion_rate": counts["completed_final_answer"] / len(rows),
        "truncation_rate": counts["truncated"] / len(rows),
        "gsm8k_accuracy": correct / len(rows) if correct is not None else None,
    }


class CounterCheck:
    def __init__(self, model: str) -> None:
        self.model = model
        self.previous: dict[tuple, float] = {}
        self.resets: set[str] = set()
        self.previous_start: float | None = None

    def observe(self, raw: str) -> None:
        counters = {}
        for family in text_string_to_metric_families(raw):
            for sample in family.samples:
                if sample.name == "process_start_time_seconds":
                    if self.previous_start is not None and sample.value != self.previous_start:
                        self.resets.add(sample.name)
                    self.previous_start = sample.value
                if sample.name in COUNTERS and _matches_model(sample.labels, self.model):
                    key = (sample.name, tuple(sorted(sample.labels.items())))
                    counters[key] = sample.value
                    if sample.value < self.previous.get(key, sample.value):
                        self.resets.add(sample.name)
        for key in self.previous.keys() - counters.keys():
            self.resets.add(key[0])
        self.previous.update(counters)


async def drain(fetch, model: str) -> str:
    """Require two successive scrapes with no running or waiting requests."""
    deadline = time.monotonic() + 60
    idle = 0
    while time.monotonic() < deadline:
        raw = await fetch()
        load = parse_load_sample(raw, model)
        if ("running" not in load) or ("waiting" not in load):
            raise ValueError("metrics omit running/waiting gauges required to verify drain")
        idle = idle + 1 if load["running"] == load["waiting"] == 0 else 0
        if idle == 2:
            return raw
        await asyncio.sleep(0.25)
    raise TimeoutError("server workload did not drain within 60 seconds")


async def monitor_loop_lag(stop: asyncio.Event, samples: list[float]) -> None:
    while not stop.is_set():
        start = time.monotonic()
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.10)
        except TimeoutError:
            samples.append(max(0, (time.monotonic() - start - 0.10) * 1000))


def load_summary(sampler: MetricsSampler, before: str, after: str, model: str) -> dict[str, Any]:
    summary = summarize_load(sampler.samples, sampler.errors)
    before_load = parse_load_sample(before, model)
    after_load = parse_load_sample(after, model)
    for key in ("preemptions", "prompt_tokens", "generation_tokens"):
        if key in before_load and key in after_load:
            summary[key] = after_load[key] - before_load[key]
    return summary


async def run_cell(
    args: argparse.Namespace,
    client: StreamingChatClient,
    metrics: StreamingChatClient,
    prompt_rows: list[Prompt],
    references: dict[str, str],
    metadata: dict[str, Any],
    cell: Cell,
    out: Path,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=False)
    generation = GenerationSettings(
        temperature=0.7 if cell.sampler == "sample" else 0,
        top_p=0.8 if cell.sampler == "sample" else 1,
        top_k=20 if cell.sampler == "sample" else None,
        seed=cell.seed,
        max_tokens=cell.max_tokens,
    )
    prompts = [
        replace(
            prompt,
            max_tokens=cell.max_tokens,
            chat_template_kwargs={"enable_thinking": cell.mode == "on"},
        )
        for prompt in prompt_rows
    ]
    parser = metadata["extra"].get("native_reasoning_parser", "false").lower()
    skip_special_tokens = False if parser in {"0", "false", "none", "off"} else None
    write_json(
        out / "metadata.json",
        {
            **metadata,
            "cell": cell.to_dict(),
            "generation": asdict(generation),
            "prompt_ids": [prompt.id for prompt in prompts],
            "request_seed_rule": "same seed for every request in the cell",
            "chat_template_kwargs": {"enable_thinking": cell.mode == "on"},
            "skip_special_tokens": skip_special_tokens,
            "started_at": datetime.now(UTC).isoformat(),
        },
    )
    wall_start = time.monotonic()
    metrics_url = f"{client.base_url}/metrics"

    async def fetch() -> str:
        response = await metrics.http.get(metrics_url)
        response.raise_for_status()
        return response.text

    check = CounterCheck(client.model)

    async def checked_fetch() -> str:
        raw = await fetch()
        check.observe(raw)
        return raw

    await drain(fetch, client.model)
    warmup_started = time.monotonic()
    warmup = await _execute_requests(
        client,
        prompts,
        cell.warmup_requests,
        cell.concurrency,
        generation,
        store_output=False,
        increment_seed=False,
        skip_special_tokens=skip_special_tokens,
    )
    warmup_seconds = time.monotonic() - warmup_started
    before = await drain(checked_fetch, client.model)
    (out / "metrics_before.prom").write_text(before)
    sampler = MetricsSampler(checked_fetch, args.metrics_interval, model=client.model)
    sampler.start()
    loop_stop = asyncio.Event()
    loop_lag: list[float] = []
    watchdog = asyncio.create_task(monitor_loop_lag(loop_stop, loop_lag))
    timed_start = time.monotonic()
    cpu_start = time.process_time()
    try:
        measured = await _execute_requests(
            client,
            prompts,
            cell.requests,
            cell.concurrency,
            generation,
            store_output=True,
            increment_seed=False,
            skip_special_tokens=skip_special_tokens,
        )
        seconds = time.monotonic() - timed_start
        cpu_seconds = time.process_time() - cpu_start
    finally:
        loop_stop.set()
        await watchdog
        await sampler.stop()
    after = await drain(checked_fetch, client.model)
    (out / "metrics_after.prom").write_text(after)
    write_jsonl(out / "metrics_timeseries.jsonl", sampler.samples)
    write_jsonl(out / "warmup.jsonl", (request_artifact(row) for row in warmup))
    failures = [
        {"phase": phase, "request_index": row.request_index, "error": row.error}
        for phase, requests in (("warmup", warmup), ("timing", measured))
        for row in requests
        if row.error
    ]
    if failures:
        write_jsonl(out / "restricted-request-errors.jsonl", failures)
    # Preserve decoded GSM8K sampling responses apart from numeric timing data.
    if cell.slice == "math-gsm8k" and cell.sampler == "sample":
        write_jsonl(
            out / "restricted-decoded.jsonl",
            (
                {
                    "request_index": row.request_index,
                    "prompt_id": row.prompt_id,
                    "reasoning_output": row.reasoning_output,
                    "final_output": final_channel(row, cell.mode),
                    "raw_final_delta_text": row.final_output,
                }
                for row in measured
            ),
        )
    rows = [
        {
            **request_artifact(row),
            **request_quality(row, cell.mode, references),
        }
        for row in measured
    ]
    write_jsonl(out / "requests.jsonl", rows)
    reasons = []
    if any(
        row.status_code == 200 and (row.completion_tokens is None or row.prompt_tokens is None)
        for row in measured
    ):
        reasons.append("missing token usage on HTTP 200")
    load = load_summary(sampler, before, after, client.model)
    spec: dict[str, Any] = {"enabled": False}
    try:
        spec = speculative_delta(
            parse_speculative_snapshot(before, client.model),
            parse_speculative_snapshot(after, client.model),
        )
    except ValueError as error:
        reasons.append(str(error))
    if check.resets:
        reasons.append(f"counters reset or disappeared: {', '.join(sorted(check.resets))}")
    if (args.arm != "plain") != (spec.get("draft_tokens", 0) > 0 and spec.get("drafts", 0) > 0):
        reasons.append("expected active speculation" if args.arm != "plain" else "plain speculated")
    if load.get("preemptions") is None or not load.get("kv_cache_usage"):
        reasons.append("missing vLLM load metrics")
    if cell.concurrency == 128 and not load.get("waiting"):
        reasons.append("missing wait gauge at high load")
    summary = summarize(measured, seconds, spec)
    if summary["requests"]["success_rate"] < 0.99:
        reasons.append("request success below 99%")
    if summary["tokens"]["output_tokens_per_second"] <= 0:
        reasons.append("output throughput unavailable")
    if any(not row.success for row in warmup):
        reasons.append("failed warmup")
    summary.update(
        {
            "warmup": {
                "requests": len(warmup),
                "failed": sum(not row.success for row in warmup),
                "wall_seconds": warmup_seconds,
            },
            "load": load,
            "quality": quality_summary(rows, cell.slice == "math-gsm8k"),
            "valid": not reasons,
            "reasons": reasons,
            "client": {
                "process_cpu_seconds": cpu_seconds,
                "cpu_core_fraction": cpu_seconds / seconds,
                "event_loop_lag_ms": distribution(loop_lag),
                "connection_limit": None,
                "cpu_affinity_count": len(os.sched_getaffinity(0)),
            },
            "full_cell_wall_seconds": time.monotonic() - wall_start,
        }
    )
    write_json(out / "summary.json", summary)
    return summary


async def run_deployment(args: argparse.Namespace, command: str) -> None:
    selected = [
        deployment
        for deployment in load_matrix(args)
        if deployment["arm"] == args.arm and deployment["k"] == args.k
    ]
    if len(selected) != 1:
        raise ValueError("deployment does not occur in this matrix")
    if args.request_timeout <= 0 or args.metrics_interval <= 0:
        raise ValueError("request timeout and metrics interval must be positive")
    extra = metadata_args(args.metadata)
    required = {
        "target_model",
        "target_revision",
        "target_tensor_parallel_size",
        "node",
        "physical_gpu",
        "slurm_job_id",
        "deployment_id",
    }
    if args.arm != "plain":
        required.add("checkpoint_sha256")
    missing = required - extra.keys()
    if missing:
        raise ValueError(f"campaign metadata missing: {', '.join(sorted(missing))}")
    if extra["target_tensor_parallel_size"] != {"8b": "1", "70b": "4"}[args.size]:
        raise ValueError("target TP does not match campaign size")
    manifest, prompts, references = load_corpus(args.corpus)
    metadata = {
        "size": args.size,
        "stage": args.stage,
        "block": args.block,
        "partition": args.partition,
        "partitions": args.partitions,
        "arm": args.arm,
        "k": args.k,
        "model": args.model,
        "base_url": args.base_url,
        "corpus_sha256": manifest["corpus_sha256"],
        "gsm8k_references_sha256": manifest["gsm8k_references_sha256"],
        "selection_sha256": file_sha256(args.selection) if args.selection else None,
        "source_revision": _git_revision(),
        "client_command": command,
        "extra": extra,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    status_path = args.out / "timing.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    cells = [
        Cell(**{key: value for key, value in cell.items() if key != "id"})
        for cell in selected[0]["cells"]
    ]
    existing = [cell.id for cell in cells if (args.out / "cells" / cell.id).exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite cells: {', '.join(existing)}")
    records = []
    async with (
        StreamingChatClient(
            args.base_url, args.model, None, timeout_seconds=args.request_timeout
        ) as client,
        StreamingChatClient(args.base_url, args.model, None, timeout_seconds=10) as metrics,
    ):
        for cell in cells:
            prompt_rows = prompts[cell.slice]
            members = prompt_rows[8:] if args.stage in {"confirm", "matched"} else prompt_rows[:8]
            if args.stage == "smoke":
                members = members[:2]
            print(json.dumps({"cell": cell.id, "state": "starting"}), flush=True)
            summary = await run_cell(
                args,
                client,
                metrics,
                members,
                references,
                metadata,
                cell,
                args.out / "cells" / cell.id,
            )
            records.append(
                {"cell": cell.id, "valid": summary["valid"], "reasons": summary["reasons"]}
            )
            print(json.dumps(records[-1]), flush=True)
    valid = all(row["valid"] for row in records)
    write_json(status_path, {**metadata, "valid": valid, "cells": records})
    if not valid:
        raise SystemExit(1)
