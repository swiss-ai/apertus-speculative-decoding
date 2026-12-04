"""Reduce the Chonk draft-length matrix without exporting prompts or continuations."""

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median, quantiles

from forced_prefix.chonk_prefix_cases import MAX_ABS, MAX_RMS, PINNED_VLLM, fixture_groups
from greedy_diagnostics import greedy_report
from matrix_inputs import (
    ARMS,
    BASELINE,
    BLOCKS,
    PAIRINGS,
    PROMPT_HASH,
    QUALITY_FLOOR,
    REQUESTS,
    SAMPLES,
    SEED,
    TOKENIZER_HASH,
    add_blocks,
    block_roots,
    cli,
    matrix_cells,
    read,
    require,
    write,
)
from quality import quality_report

ROLLOUT = Path(__file__).resolve().parents[1]
sys.path.extend(
    (str(ROLLOUT), str(ROLLOUT / "adaptive-v028"), str(ROLLOUT.parent / "chonk-admission"))
)

from measure import RANKS, WINDOW, configuration, observation, rank_summary  # noqa: E402
from reduce_live import (  # noqa: E402
    MATCH,
    device_memory,
    digest,
    increments,
    prom,
    scheduler,
    serving_log,
    spread,
)
from verify_depth import report as verification_counts  # noqa: E402

FIXED_LOADS = (1, 16)
FIXED_OUTPUT = 256
POOL = 16 * 2**30
CANDIDATES = ("compact-k5", "compact-k7")
COMMON = (
    "pool_bytes_per_rank",
    "target_model",
    "target_manifest_sha256",
    "target_revision",
    "target_tensor_parallel_size",
    "drafter_model",
    "drafter_manifest_sha256",
    "image_sha256",
    "overlay_manifest_sha256",
    "corpus_sha256",
)
DEPLOYMENT = (
    "deployment_id",
    "branch",
    "commit",
    "job",
    "node",
    "arm",
    "backend",
    "configured_depth",
    "serve_command_sha256",
    "block",
    "smoke_job",
)
PROVENANCE = COMMON + DEPLOYMENT
TIMINGS = ("queue_time_ms", "generation_time_ms")


def jsonl(path):
    with path.open() as f:
        yield from (json.loads(line) for line in f)


def p99(values):
    return quantiles(values, n=100, method="inclusive")[98]


def value_hash(values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def allocation(run, block):
    require((run / "complete-time.txt").is_file(), f"incomplete allocation {run.name}")
    status = (run / "arm-status.txt").read_text().splitlines()
    order = [line.split()[0] for line in status]
    expected_arms = (*ARMS, "plain-long") if block == "serial" else ARMS
    require(
        len(order) == len(expected_arms) and set(order) == set(expected_arms),
        "unexpected deployment order",
    )
    require(all(line.split()[1:] == ["0"] for line in status), "one or more deployments failed")
    require(order == (run / "arm-order.txt").read_text().splitlines(), "deployment order changed")
    require((run / "long-block.txt").read_text().strip() == block, "unexpected allocation label")
    meta = dict(line.split("=", 1) for line in (run / "launch.txt").read_text().splitlines())
    prompt_sha = digest(run / "prompts.json")
    require(prompt_sha == PROMPT_HASH, "unexpected prompt manifest")
    return {k: meta[k] for k in ("branch", "commit", "job", "node")} | {
        "block": block,
        "arm_order": order,
        "complete_time": (run / "complete-time.txt").read_text().strip(),
        "input_manifest_sha256": digest(run / "inputs.sha256"),
        "environment_sha256": digest(run / "environment.toml"),
    }


def provenance(meta, run, arm, path):
    record = {k: meta["provenance"][k] for k in PROVENANCE}
    for field in ("branch", "commit", "job", "node"):
        require(str(record[field]) == run[field], f"{field} differs from allocation receipt")
    require(
        record["arm"] == arm
        and record["block"] == run["block"]
        and record["backend"] == arm.split("-")[0]
        and record["deployment_id"] == run["job"] + "-" + arm
        and record["overlay_manifest_sha256"] == digest(path / "patched-overlay/SHA256SUMS")
        and record["serve_command_sha256"] == digest(path / "serve-command.sh")
        and record["configured_depth"] == int(arm[-1])
        and record["pool_bytes_per_rank"] == POOL
        and record["target_tensor_parallel_size"] == 1
        and record["corpus_sha256"] == PROMPT_HASH,
        "unexpected measured runtime configuration",
    )
    raw = read(path / "deployment.json")
    require(all(record[k] == raw[k] for k in PROVENANCE), "deployment provenance changed")
    # Retain model names and hashes. The protected launch record retains filesystem paths.
    return record | {key: Path(record[key]).name for key in ("target_model", "drafter_model")}


def depth(path, k):
    counts = verification_counts(path / "before.prom", path / "after.prom", k)
    require(counts == read(path / "depth.json"), "verification receipt differs from raw counters")
    return counts | {
        "mean_accepted_drafts_per_proposal": counts["accepted_tokens"] / counts["draft_events"],
        "mean_verified_drafts_per_proposal": (
            counts["verified_draft_tokens"] / counts["draft_events"]
        ),
        "accepted_fraction_of_verified": counts["accepted_tokens"]
        / counts["verified_draft_tokens"],
    }


def server_times(row):
    metrics = row["engine_metrics"]
    require(
        isinstance(metrics, dict)
        and all(
            isinstance(metrics.get(k), (float, int))
            and math.isfinite(metrics[k])
            and metrics[k] >= 0
            for k in TIMINGS
        ),
        "missing request timing metrics",
    )
    return {k.removesuffix("_ms") + "_s": metrics[k] / 1000 for k in TIMINGS}


def check_natural_row(row, forbidden, expected_round):
    ids = row["output_ids"]
    require(
        row["error"] is None
        and row["status"] == 200
        and row["round"] == expected_round
        and row["seed"] == SEED + SAMPLES * row["prompt_idx"] + row["sample"]
        and 0 < len(ids) == row["completion_tokens"] <= row["max_tokens"]
        and row["max_tokens"] + row["prompt_n"] == 16384
        and row["forbidden_count"] == 0
        and forbidden.isdisjoint(ids)
        and row["finish_reason"] in ("stop", "length")
        and row["t_start"] <= row["t_first"] <= row["t_end"]
        and math.isclose(row["ttft"], row["t_first"] - row["t_start"], abs_tol=1e-6)
        and math.isclose(row["latency"], row["t_end"] - row["t_start"], abs_tol=1e-6),
        "unexpected full-round request",
    )
    row.update(server_times(row))
    del row["output_ids"]
    return row


def natural_cell(path, run, arm, round_number):
    meta, summary = (read(path / name) for name in ("metadata.json", "summary.json"))
    configured = provenance(meta, run, arm, path.parent)
    expected_prompts = list(range(round_number * SAMPLES, (round_number + 1) * SAMPLES))
    forbidden = set(meta["forbidden_ids"])
    require(
        meta["prompts"] == expected_prompts
        and meta["round"] == summary["round"] == round_number
        and meta["mask"] == summary["mask"] == "on"
        and meta["routing"] == "natural data parallel"
        and meta["prompts_sha256"] == PROMPT_HASH
        and meta["tokenizer_sha256"] == TOKENIZER_HASH
        and meta["seed_base"] == SEED
        and meta["samples"] == SAMPLES
        and meta["context"] == 16384
        and meta["temperature"] == meta["top_p"] == 1
        and meta["stop_token_ids"] == [12]
        and len(forbidden) == 120
        and str(meta["job_id"]) == run["job"]
        and summary["passed"]
        and summary["n_requests"] == summary["n_ok"] == summary["server_timed_requests"] == REQUESTS
        and summary["n_errors"] == summary["forbidden_token_count"] == 0
        and read(path / "probes.json")["passed"],
        "full-round metadata or gate differs from frozen workload",
    )
    rows = [
        check_natural_row(row, forbidden, round_number) for row in jsonl(path / "requests.jsonl")
    ]
    keys = [(r["prompt_idx"], r["sample"]) for r in rows]
    require(
        keys == [(p, s) for p in expected_prompts for s in range(SAMPLES)],
        "request records differ from prompt-major sample identities",
    )
    reconstruction = [
        [r[k] for k in ("prompt_idx", "sample", "seed", "prompt_n", "max_tokens")] for r in rows
    ]
    start = summary["t_start"]
    first_done = min(r["t_end"] for r in rows)
    last = max(rows, key=lambda r: r["t_end"])
    end = last["t_end"]
    elapsed = end - start
    tokens = sum(r["completion_tokens"] for r in rows)
    require(
        elapsed > 0
        and math.isclose(elapsed, summary["wall_s"], abs_tol=1e-6)
        and math.isclose(end, summary["t_end"], abs_tol=1e-6)
        and all(r["t_start"] >= start for r in rows)
        and tokens == summary["total_tokens"]
        and all(last[field] == value for field, value in summary["last"].items()),
        "full-round summary disagrees with raw requests",
    )
    telemetry = scheduler(path.parent / "scheduler.jsonl", start, end, first_done)
    require(telemetry and telemetry["four_engine_drain"], "four-engine scheduler samples missing")
    counts = increments(prom(path / "before.prom"), prom(path / "after.prom"))
    require(
        all("vllm:num_preemptions_total" in counts[str(rank)] for rank in RANKS),
        "preemption counters missing",
    )
    return {
        "provenance": configured,
        "input_identity": value_hash([meta[k] for k in MATCH] + [reconstruction]),
        "meta_sha256": digest(path / "metadata.json"),
        "request_sha256": digest(path / "requests.jsonl"),
        "summary_sha256": digest(path / "summary.json"),
        "requests": len(rows),
        "group_s": elapsed,
        "generated_tokens": tokens,
        "tokens_per_s": tokens / elapsed,
        "output_lengths": spread([r["completion_tokens"] for r in rows]),
        "finish_reasons": dict(Counter(r["finish_reason"] for r in rows)),
        "p99_request_s": p99([r["latency"] for r in rows]),
        "p99_client_ttft_s": p99([r["ttft"] for r in rows]),
        "p99_server_queue_s": p99([r["queue_time_s"] for r in rows]),
        "first_client_completion_s": first_done - start,
        "requests_streaming_before_first_completion": sum(r["t_first"] <= first_done for r in rows),
        "last": {
            k: last[k]
            for k in (
                "prompt_idx",
                "sample",
                "completion_tokens",
                "finish_reason",
                "queue_time_s",
                "generation_time_s",
            )
        }
        | {
            "dispatch_offset_s": last["t_start"] - start,
            "client_ttft_s": last["ttft"],
            "client_from_first_token_s": end - last["t_first"],
        },
        "preemptions_by_engine": {
            rank: counts[str(rank)]["vllm:num_preemptions_total"] for rank in RANKS
        },
        "scheduler": telemetry,
        "startup": dict(serving_log(path.parent / "serve.log") or {}),
        "peak_device_memory_mib": device_memory(path.parent / "gpu.csv"),
        "depth": depth(path, int(arm[-1])),
    }


def admission(path, configured, run, arm):
    require(
        provenance(read(path / "metadata.json"), run, arm, path.parent) == configured,
        "initial-admission deployment differs from fixed-work deployment",
    )
    meta = read(path / "summary.json")
    require(
        meta["offered_per_rank"] == {str(rank): 64 for rank in RANKS}
        and meta["http_200"] == REQUESTS
        and meta["errors"] == meta["forbidden_tokens_seen"] == 0
        and meta["round"] == 6
        and meta["manifest_sha256"] == PROMPT_HASH
        and meta["tokenizer_sha256"] == TOKENIZER_HASH
        and read(path / "probes.json")["passed"],
        "invalid controlled initial-admission measurement",
    )
    raw_rows = read(path / "offered.json")
    require(len(raw_rows) == REQUESTS, "incomplete admission offers")
    first_done = min((r["completed"] for r in raw_rows if "completed" in r), default=math.inf)
    both = {rank: [] for rank in RANKS}
    totals = []
    for record in jsonl(path / "gauges.jsonl"):
        observed = observation(record, meta["start"])
        if not observed or record["end"] >= first_done:
            continue
        offered = [r["num_requests_running"] + r["num_requests_waiting"] for r in observed.values()]
        require(max(offered) <= 64, "engine exceeded fixed offers")
        if offered != [64] * len(RANKS):
            continue
        for rank, values in observed.items():
            both[rank].append((record["end"] - meta["start"], values))
        totals.append(sum(r["num_requests_running"] for r in observed.values()))
    cache = configuration(path / "before.prom")
    require(
        cache["enable_prefix_caching"] == "False" and cache["cache_dtype"] == "fp8",
        "admission cache policy changed",
    )
    require(totals, "no four-engine samples under full offer in the first ten seconds")
    return {
        "cache": cache,
        "window_s": WINDOW,
        "simultaneous_full_offer_scrapes": len(totals),
        "simultaneous_running_per_node": spread(totals),
        "running_waiting_by_engine": {rank: rank_summary(rows) for rank, rows in both.items()},
        "gauges_sha256": digest(path / "gauges.jsonl"),
    }


def fixed_measurement(path, n, repeat, k, forbidden, fixed_provenance):
    meta = read(path / "summary.json")
    require(
        read(path / "metadata.json")["provenance"] == fixed_provenance,
        "fixed-work cell provenance changed",
    )
    rows = list(jsonl(path / "requests.jsonl"))
    wall = max(r["t_end"] for r in rows) - min(r["t_start"] for r in rows)
    require(
        len(rows) == len(RANKS) * n
        and {(r["rank"], r["slot"]) for r in rows} == {(r, i) for r in RANKS for i in range(n)}
        and all(
            r["error"] is None
            and r["status"] == 200
            and r["seed"] == SEED + SAMPLES * r["prompt_idx"] + len(RANKS) * r["slot"] + r["rank"]
            and r["finish_reason"] == "length"
            and len(r["output_ids"]) == FIXED_OUTPUT
            and forbidden.isdisjoint(r["output_ids"])
            for r in rows
        )
        and meta["passed"]
        and not meta["profile"]
        and meta["per_rank"] == n
        and meta["repeat"] == repeat
        and meta["completion_tokens_per_request"] == FIXED_OUTPUT
        and meta["generated_tokens"] == len(rows) * FIXED_OUTPUT
        and meta["request_errors"] == meta["forbidden_tokens"] == 0
        and wall > 0
        and math.isclose(wall, meta["wall_s"], abs_tol=1e-6),
        "fixed-work request or summary checks failed",
    )
    queue = [server_times(row)["queue_time_s"] for row in rows]
    counts = increments(prom(path / "before.prom"), prom(path / "after.prom"))
    preemptions = [counts[str(r)]["vllm:num_preemptions_total"] for r in RANKS]
    gauge = any(
        {
            int(labels.get("engine", labels.get("engine_id", -1))): value
            for metric, labels, value in sample.get("gauges", [])
            if metric == "vllm:num_requests_running"
        }
        == {r: n for r in RANKS}
        for sample in jsonl(path / "gauges.jsonl")
    )
    return {
        "n_per_rank": n,
        "repeat": repeat,
        "wall_s": wall,
        "generated_tokens": meta["generated_tokens"],
        "tokens_per_s": meta["generated_tokens"] / wall,
        "median_server_generation_s": meta["median_generation_s"],
        "median_server_queue_s": median(queue),
        "simultaneous_exact_batch_observed": gauge,
        "no_preemption": not any(preemptions),
        "preemptions_by_engine": dict(zip(RANKS, preemptions, strict=True)),
        "depth": depth(path, k),
        "request_sha256": digest(path / "requests.jsonl"),
    }


def fixed_arm(path, run, arm, forbidden):
    meta = read(path / "metadata.json")
    configured = provenance(meta, run, arm, path.parent)
    require(
        meta["manifest_sha256"] == PROMPT_HASH
        and meta["tokenizer_sha256"] == TOKENIZER_HASH
        and meta["selected_round"] == 6
        and meta["prompt_idx"] == 6 * SAMPLES
        and meta["loads"] == list(FIXED_LOADS)
        and meta["output_tokens"] == FIXED_OUTPUT
        and meta["temperature"] == meta["top_p"] == 1
        and meta["timing_repeats"] == 2
        and meta["ignore_eos"]
        and read(path / "probes.json")["passed"],
        "fixed-work metadata or mask canary differs from planned workload",
    )
    return {
        "provenance": configured,
        "input_identity": value_hash(
            [meta[k] for k in ("prompt_idx", "prompt_tokens", "seed_rule")]
        ),
        "cells": {
            f"n{n}-r{rep}": fixed_measurement(
                path / f"timing-r{rep}-n{n}", n, rep, int(arm[-1]), forbidden, meta["provenance"]
            )
            for n in FIXED_LOADS
            for rep in range(2)
        },
    }


def relative(left, right):
    return {
        "left_s": left["group_s"],
        "right_s": right["group_s"],
        "time_saved_fraction": 1 - right["group_s"] / left["group_s"],
        "throughput_ratio": right["tokens_per_s"] / left["tokens_per_s"],
        "output_tokens_ratio": right["generated_tokens"] / left["generated_tokens"],
        "last_queue_delta_s": right["last"]["queue_time_s"] - left["last"]["queue_time_s"],
        "last_post_first_token_delta_s": (
            right["last"]["client_from_first_token_s"] - left["last"]["client_from_first_token_s"]
        ),
    }


def timing_contrasts(blocks):
    comparisons = {}
    for left, right in PAIRINGS:
        pairs = {block: relative(by_arm[left], by_arm[right]) for block, by_arm in blocks.items()}
        slow, other = list(pairs.values())[:2], list(pairs.values())[2:]
        slow_gains = [p["time_saved_fraction"] for p in slow]
        between_repeat_range = max(slow_gains) - min(slow_gains)
        other_wins = sum(p["right_s"] < p["left_s"] for p in other)
        pooled_other = 1 - sum(p["right_s"] for p in other) / sum(p["left_s"] for p in other)
        comparisons[f"{right}_vs_{left}"] = {
            "left": left,
            "right": right,
            "pairs": pairs,
            "slow_pair_gain_mean": mean(slow_gains),
            "slow_pair_gain_range": between_repeat_range,
            "replication_wins": other_wins,
            "replication_pooled_gain": pooled_other,
            "passes_engineering_timing_gate": (
                min(slow_gains) > 0
                and mean(slow_gains) > between_repeat_range
                and other_wins >= 2
                and pooled_other > 0
            )
            if left == BASELINE and right in CANDIDATES
            else None,
        }
    return comparisons


def fixed_contrasts(arms):
    return {
        f"{right}_vs_{left}": {
            name: {
                "left_s": a["wall_s"],
                "right_s": b["wall_s"],
                "observed_matched_batch_without_preemption": all(
                    cell["simultaneous_exact_batch_observed"] and cell["no_preemption"]
                    for cell in (a, b)
                ),
                "measured_time_saved_fraction": 1 - b["wall_s"] / a["wall_s"],
                "accepted_drafts_per_proposal_delta": (
                    b["depth"]["mean_accepted_drafts_per_proposal"]
                    - a["depth"]["mean_accepted_drafts_per_proposal"]
                ),
            }
            for name, a in arms[left]["cells"].items()
            for b in (arms[right]["cells"][name],)
        }
        for left, right in PAIRINGS
    }


def reduce_smoke(smoke, allocation_record):
    manifest = read(smoke / "prompts.json")
    forbidden = set(manifest["forbidden_token_ids"])
    require(len(forbidden) == 120, "unexpected smoke mask")
    fixed = {
        arm: fixed_arm(smoke / arm / "fixed", allocation_record, arm, forbidden) for arm in ARMS
    }
    require(len({r["input_identity"] for r in fixed.values()}) == 1, "fixed inputs differ")
    prefix_checks = {}
    for k in (5, 7):
        prefix = smoke / f"kda-prefixes-k{k}.json"
        context = smoke / f"snapshot-k{k}/commit-context.json"
        require(read(context)["passed"], "compact commit-context gate failed")
        prefix_checks[k] = {
            "trained_prefix_receipt_sha256": digest(prefix),
            "commit_context_receipt_sha256": digest(context),
        }
    return {
        arm: {
            "admission": admission(
                smoke / arm / "window", row["provenance"], allocation_record, arm
            ),
            "fixed_work": row,
            "greedy_depth": depth(smoke / arm / "greedy", int(arm[-1])),
            "peak_device_memory_mib": device_memory(smoke / arm / "gpu.csv"),
            "exact_prefix_gate": prefix_checks.get(int(arm[-1])),
        }
        for arm, row in fixed.items()
    }


def forced_prefix_result(run, archive, serial_run, serial):
    meta = dict(line.split("=", 1) for line in (run / "allocation.txt").read_text().splitlines())
    require(
        run.name == f"run-{meta['job']}" and meta["serial_job"] == serial["job"],
        "forced-prefix allocation used a different serial control",
    )
    for name, reference in (
        ("serial-allocation.txt", "launch.txt"),
        ("serial-model-overlay.sha256", "applied-overlay.sha256"),
        ("environment.toml", "environment.toml"),
        ("target.sha256", "target.sha256"),
        ("drafter.sha256", "drafter.sha256"),
    ):
        require(digest(run / name) == digest(serial_run / reference), f"prefix {name} differed")

    path = run / "prefix-score-report.json"
    report_bytes = path.read_bytes()
    report_sha = hashlib.sha256(report_bytes).hexdigest()
    raw_files = (archive / "raw-files.sha256").read_bytes()
    raw_sha = hashlib.sha256(raw_files).hexdigest()
    require(
        archive.name == f"job-{meta['job']}"
        and f"{raw_sha}  ./raw-files.sha256" in (archive / "SHA256SUMS").read_text().splitlines()
        and f"{report_sha}  {run.name}/{path.name}".encode() in raw_files.splitlines(),
        "forced-prefix report checksum differs from the protected archive",
    )
    receipt = json.loads(report_bytes)
    require(
        receipt["vllm_commit"] == PINNED_VLLM
        and receipt["max_abs_tolerance"] == MAX_ABS
        and receipt["rms_tolerance"] == MAX_RMS,
        "unexpected forced-prefix tolerances or V2 runtime",
    )
    expected = Counter(
        (arm, group, offered, accepted)
        for arm in ARMS
        for group, fixtures in fixture_groups(int(arm[-1])).items()
        for offered, accepted in fixtures
    )
    cases = receipt["cases"]
    actual = Counter((row["arm"], row["group"], row["offered"], row["accepted"]) for row in cases)
    require(actual == expected, "incomplete forced-prefix score coverage")
    checks = []
    for row in cases:
        if row["group"] == "ragged" and row["accepted"] == 1:
            require(
                row["observation_is_terminal"] is True and row["post_commit_offered"] == 1,
                "missing short terminal forced-prefix observation",
            )
        for stage in ("verify", "after"):
            detail = row[stage]
            require(len(detail["against_serial"]) == 2, "missing exact-history plain repeat")
            checks.extend([detail["serial_repeat"], *detail["against_serial"]])
    passed = all(row["max_abs"] <= MAX_ABS and row["rms"] <= MAX_RMS for row in checks)
    require(receipt["passed"] is passed, "inconsistent forced-prefix score verdict")
    if passed:
        require((run / "complete-time.txt").is_file(), "incomplete forced-prefix allocation")
    return {
        "job": meta["job"],
        "node": meta["node"],
        "diagnostic_commit": (run / "diagnostic-commit.txt").read_text().strip(),
        "report_sha256": report_sha,
        "cases": len(cases),
        "score_comparisons": len(checks),
        "maximum_absolute_logit_delta": max(row["max_abs"] for row in checks),
        "maximum_rms_logit_delta": max(row["rms"] for row in checks),
        "absolute_tolerance": MAX_ABS,
        "rms_tolerance": MAX_RMS,
        "passed": passed,
    }


def reduce(smoke, roots, grades=None, serial_run=None, prefix_run=None, prefix_archive=None):
    run_jobs = {block: allocation(path, block) for block, path in roots.items()}
    smoke_job = allocation(smoke, "smoke")
    require(
        len({r["job"] for r in (*run_jobs.values(), smoke_job)}) == len(BLOCKS) + 1,
        "repeated allocation",
    )
    require(
        all(
            r["commit"] == smoke_job["commit"]
            and r["environment_sha256"] == smoke_job["environment_sha256"]
            for r in run_jobs.values()
        ),
        "smoke and full runs have different code or image configuration",
    )
    full = {block: {} for block in BLOCKS}
    for _, arm, block, round_number, path in matrix_cells(roots):
        full[block][arm] = natural_cell(path, run_jobs[block], arm, round_number)
    for block, arms in full.items():
        require(
            len({cell["input_identity"] for cell in arms.values()}) == 1,
            f"inputs differ across arms in {block}",
        )
    require(
        full["round-6-r0"][BASELINE]["input_identity"]
        == full["round-6-r1"][BASELINE]["input_identity"],
        "the round 6 blocks used different prompts or sampling",
    )
    smoke_arms = reduce_smoke(smoke, smoke_job)
    forbidden = set(read(smoke / "prompts.json")["forbidden_token_ids"])
    greedy = {block: greedy_report(path, BLOCKS[block], forbidden) for block, path in roots.items()}
    greedy["smoke"] = greedy_report(smoke, 6, forbidden)
    reference = full["round-6-r0"][BASELINE]["provenance"]
    for arms in full.values():
        for cell in arms.values():
            config = cell["provenance"]
            require(str(config["smoke_job"]) == smoke_job["job"], "unmatched smoke gate")
            require(
                all(config[key] == reference[key] for key in COMMON),
                "common deployment settings differ across full cells",
            )
    for arm, smoke_arm in smoke_arms.items():
        record = smoke_arm["fixed_work"]
        require(
            all(record["provenance"][key] == reference[key] for key in COMMON),
            f"smoke and full settings differ for {arm}",
        )

    prefix_scores = None
    if serial_run is not None:
        serial = allocation(serial_run, "serial")
        require(
            serial["environment_sha256"] == smoke_job["environment_sha256"],
            "serial and experimental image configuration differ",
        )
        for arm in ARMS:
            arm_path = serial_run / arm
            serial_config = provenance(
                {"provenance": read(arm_path / "deployment.json")}, serial, arm, arm_path
            )
            require(
                all(serial_config[k] == reference[k] for k in COMMON),
                "serial and experimental deployments differ",
            )
        greedy["serial"] = {
            "allocation": serial,
            **greedy_report(serial_run, 6, forbidden, serial=True),
        }
        if prefix_run is not None:
            prefix_scores = forced_prefix_result(prefix_run, prefix_archive, serial_run, serial)

    timings = timing_contrasts(full)
    quality = quality_report(grades, full, run_jobs) if grades is not None else None
    verdict = {}
    for arm in CANDIDATES:
        key = f"{arm}_vs_{BASELINE}"
        timing_pass = timings[key]["passes_engineering_timing_gate"]
        quality_pass = quality["pooled"][key]["passes_promotion_quality_gate"] if quality else None
        prefix_pass = prefix_scores["passed"] if prefix_scores is not None else None
        recommendation = None
        comparison_failed = quality_pass is not None and not (timing_pass and quality_pass)
        if prefix_pass is False or comparison_failed:
            recommendation = False
        elif timing_pass and quality_pass and prefix_pass:
            recommendation = True
        verdict[arm] = {
            "timing_gate": timing_pass,
            "quality_gate": quality_pass,
            "forced_prefix_target_score_gate": prefix_pass,
            "recommend_promotion": recommendation,
        }
    return {
        "study": "Chonk v0.2 fixed draft-length development matrix",
        "quality_promotion_lower_bound": QUALITY_FLOOR,
        "full_cells": len(BLOCKS) * len(ARMS),
        "successful_requests": sum(c["requests"] for arms in full.values() for c in arms.values()),
        "allocations": run_jobs,
        "smoke_allocation": smoke_job,
        "full": full,
        "smoke": smoke_arms,
        "greedy_diagnostics": greedy,
        "forced_prefix_scores": prefix_scores,
        "timing_contrasts": timings,
        "fixed_work_contrasts": fixed_contrasts(
            {arm: value["fixed_work"] for arm, value in smoke_arms.items()}
        ),
        "quality": quality,
        "engineering_decision": verdict,
    }


def main():
    parser = cli(__doc__)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--grades", type=Path)
    parser.add_argument(
        "--serial-run", type=Path, help="separate completed rank-0 greedy allocation"
    )
    parser.add_argument("--prefix-run", type=Path, help="archived full-target prefix allocation")
    parser.add_argument("--prefix-archive", type=Path, help="protected archive for --prefix-run")
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke-only", action="store_true")
    add_blocks(parser, required=False)
    args = parser.parse_args()
    if args.smoke_only:
        if args.block or args.grades or args.serial_run or args.prefix_run or args.prefix_archive:
            parser.error("--smoke-only takes no full matrix inputs")
        job = allocation(args.smoke, "smoke")
        forbidden = set(read(args.smoke / "prompts.json")["forbidden_token_ids"])
        write(
            args.output,
            {
                "smoke_allocation": job,
                "smoke": reduce_smoke(args.smoke, job),
                "greedy_diagnostics": greedy_report(args.smoke, 6, forbidden),
            },
        )
        return
    roots = block_roots(parser, args.block)
    incomplete_prefix = bool(args.prefix_run) != bool(args.prefix_archive)
    if incomplete_prefix or (args.prefix_run and not args.serial_run):
        parser.error("--prefix-run and --prefix-archive require each other and --serial-run")
    write(
        args.output,
        reduce(
            args.smoke, roots, args.grades, args.serial_run, args.prefix_run, args.prefix_archive
        ),
    )


if __name__ == "__main__":
    main()
