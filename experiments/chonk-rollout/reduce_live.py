"""Summarize one private Chonk rollout deployment from its archived client and server records."""

import argparse
import csv
import hashlib
import json
import math
import re
import shlex
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

BASELINE = {"plain": ("1-on", "2-off", "3-on"), "dspark-k3": ("1-on", "2-off", "3-on")}
REPLAY = {"snapshot": ("1-on", "2-on"), "recover": ("1-on", "2-on")}
RUNNER_CONTROL = {"plain-v2": ("1-on", "2-off", "3-on"), "dspark-k3": ("1-on",)}
MODES = {"baseline": BASELINE, "replay": REPLAY, "runner-control": RUNNER_CONTROL}
COUNTERS = {
    "vllm:num_preemptions_total",
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:request_queue_time_seconds_count",
    "vllm:request_queue_time_seconds_sum",
    "vllm:request_prefill_time_seconds_count",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_decode_time_seconds_count",
    "vllm:request_decode_time_seconds_sum",
}
MATCH = (
    "client_sha256",
    "prompts_sha256",
    "tokenizer_sha256",
    "round",
    "samples",
    "seed_base",
    "context",
    "temperature",
    "top_p",
    "stop_token_ids",
    "prompts",
    "forbidden_ids",
)
PROM = re.compile(r"^(?P<name>[^\s{]+)(?P<labels>\{.*\})?\s+(?P<value>\S+)(?:\s+\d+)?$")
ENGINE = re.compile(r'(?:^|[,{])(?:engine|engine_id)="([^"]+)"')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    out = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            out.update(block)
    return out.hexdigest()


def spread(numbers):
    if not numbers:
        return None
    return dict(min=min(numbers), median=median(numbers), mean=mean(numbers), max=max(numbers))


def prom(path):
    values = {}
    for line in path.read_text().splitlines():
        match = PROM.fullmatch(line)
        if match and match["name"] in COUNTERS:
            labels = match["labels"] or ""
            key = (match["name"], labels)
            if key in values:
                raise ValueError("nonunique Prometheus sample")
            values[key] = float(match["value"])
    return values


def increments(before, after):
    changes = defaultdict(Counter)
    for (name, labels), end in after.items():
        start = before.get((name, labels))
        if start is None or end < start:
            continue
        engine = ENGINE.search(labels)
        changes[engine[1] if engine else "unlabelled"][name] += end - start
    return changes


def drain_timing(samples, start, end):
    """Estimate durations between consecutive four-engine scrapes, excluding gaps."""
    complete = [s for s in samples if s[1] is not None]
    if not complete:
        return None
    max_interval = 3.0  # The sampler sleeps one second and gives HTTP two seconds.
    covered = one = four = 0.0
    active_coverage = 0.0
    engine_seconds = Counter()
    suffix_start = last_nonempty = None
    previous = None
    for t, counts, queued in samples:
        if counts is None:
            previous = suffix_start = None
            continue
        active = sum(counts)
        per_engine = {"any_engine_one_to_four_running_s": any(1 <= v <= 4 for v in counts)}
        for limit in (4, 8, 16):
            per_engine[f"all_nonidle_engines_le_{limit}_with_no_waiting_s"] = (
                queued == 0 and 0 < max(counts) <= limit
            )
        if previous is not None:
            dt = t - previous[0]
            if dt <= 0:
                raise ValueError("nonmonotonic scheduler scrapes")
            if dt <= max_interval:
                covered += dt
                one += dt * (int(previous[1] <= 1) + int(active <= 1)) / 2
                four += dt * (int(previous[1] <= 4) + int(active <= 4)) / 2
                if previous[1] > 0 and active > 0:
                    active_coverage += dt
                    for name, state in per_engine.items():
                        engine_seconds[name] += dt * (int(previous[2][name]) + int(state)) / 2
            else:
                suffix_start = None
        if queued:
            suffix_start = None
            last_nonempty = t
        elif suffix_start is None:
            suffix_start = t
        previous = t, active, per_engine
    return dict(
        complete_four_engine_samples=len(complete),
        first_sample_s=complete[0][0] - start,
        last_sample_before_end_s=end - complete[-1][0],
        max_interpolation_interval_s=max_interval,
        covered_interval_s=covered,
        max_complete_sample_gap_s=max(
            (complete[i][0] - complete[i - 1][0] for i in range(1, len(complete))), default=None
        ),
        last_observed_nonempty_queue_s=last_nonempty - start if last_nonempty is not None else None,
        first_sample_of_final_queue_empty_streak_s=(
            suffix_start - start if suffix_start is not None else None
        ),
        running_at_most_one_s=one,
        running_at_most_four_s=four,
        per_engine_active_interval_s=active_coverage,
        per_engine_occupancy_s=dict(engine_seconds),
    )


def scheduler(path, start, end, first_end):
    if not path.is_file():
        return None
    engines = defaultdict(dict)
    n = errors = 0
    max_running_before_first = None
    timeline = []
    all_engines = {"0", "1", "2", "3"}
    with path.open() as stream:
        for line in stream:
            sample = json.loads(line)
            if "error" in sample:
                if start <= sample["time"] <= end:
                    errors += 1
                    timeline.append((sample["time"], None, None))
                continue
            if not start <= sample["start"] <= sample["end"] <= end:
                continue
            n += 1
            running, waiting = {}, {}
            for name, labels, value in sample["gauges"]:
                engine = str(labels.get("engine", labels.get("engine_id", "unlabelled")))
                key = name.split(":")[-1]
                if key in ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc"):
                    engines[engine][key] = max(engines[engine].get(key, 0), value)
                if key == "num_requests_running":
                    if engine in running:
                        raise ValueError("ambiguous running gauge for an engine")
                    running[engine] = value
                elif key == "num_requests_waiting":
                    if engine in waiting:
                        raise ValueError("ambiguous waiting gauge for an engine")
                    waiting[engine] = value
            t = (sample["start"] + sample["end"]) / 2
            if running.keys() == waiting.keys() == all_engines:
                timeline.append(
                    (t, tuple(running[str(i)] for i in range(4)), sum(waiting.values()))
                )
            else:
                timeline.append((t, None, None))
            if sample["end"] <= first_end and running:
                observed = sum(running.values())
                if max_running_before_first is None or observed > max_running_before_first:
                    max_running_before_first = observed
    return dict(
        samples=n,
        collection_errors=errors,
        observed_max_by_engine=engines,
        four_engine_drain=drain_timing(timeline, start, end),
        max_sampled_total_running_before_first_client_completion=max_running_before_first,
    )


def serving_log(path, runner=None):
    """Summarize numeric startup capacity and periodic gauges over the whole deployment."""
    if not path.is_file():
        return None
    records = defaultdict(dict)
    line_gauges = re.compile(r"Engine (\d+): .*?Running: (\d+) reqs?, Waiting: (\d+) reqs?")
    capacities = re.compile(r"EngineCore_DP(\d+) .*?GPU KV cache size: ([0-9,]+) tokens")
    with path.open(errors="replace") as f:
        for line in f:
            if runner is not None:
                if "Using V2 Model Runner" in line:
                    runner["v2_worker_marker"] = True
                if "gpu_model_runner.py:" in line and "Model loading took" in line:
                    runner["legacy_gpu_model_runner_loaded_model"] = True
            gauge = line_gauges.search(line)
            if gauge:
                engine, running, waiting = (int(value) for value in gauge.groups())
                data = records[str(engine)]
                data["gauge_samples"] = data.get("gauge_samples", 0) + 1
                data["peak_running"] = max(running, data.get("peak_running", 0))
                data["peak_waiting"] = max(waiting, data.get("peak_waiting", 0))
                if running + waiting > 1:
                    data.setdefault(
                        "first_multi_request_sample", {"running": running, "waiting": waiting}
                    )
            capacity = capacities.search(line)
            if capacity:
                entry = records[str(int(capacity[1]))]
                count = int(capacity[2].replace(",", ""))
                if "configured_kv_tokens" in entry and count != entry["configured_kv_tokens"]:
                    raise ValueError("runtime capacity changed within deployment")
                entry["configured_kv_tokens"] = count
    return records


def device_memory(path):
    """Observed device-wide memory peaks over deployment startup and request rounds."""
    if not path.is_file():
        return None
    peaks = {}
    with path.open() as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            gpu = row.get("index", "")
            value = row.get("memory.used [MiB]") or ""
            if gpu.isdigit() and value.isdigit():
                peaks[gpu] = max(peaks.get(gpu, 0), int(value))
    return peaks


def load_cell(directory, signatures=None):
    fields = (
        "metadata.json",
        "probes.json",
        "requests.jsonl",
        "summary.json",
        "before.prom",
        "after.prom",
    )
    hashes = {name: digest(directory / name) for name in fields if (directory / name).is_file()}
    result = dict(state="incomplete", files=hashes)
    if "probes.json" in hashes:
        result["passed_probe"] = bool(read(directory / "probes.json").get("passed"))
    if set(fields) - hashes.keys():
        return result
    meta, summary = (read(directory / f) for f in ("metadata.json", "summary.json"))
    sampled = set(meta["prompts"])
    allow = set(meta["forbidden_ids"])
    expected = {(p, i) for p in sampled for i in range(meta["samples"])}
    if len(allow) != 120 or len(expected) != 256:
        raise ValueError("unexpected mask or group size")
    # Read each raw row, retain numeric measurements locally and discard its output IDs.
    rows = []
    with (directory / "requests.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            ids = r.pop("output_ids")
            if signatures is not None:
                payload = json.dumps(ids, separators=(",", ":")).encode("ascii")
                signatures[r["seed"]] = len(ids), hashlib.sha256(payload).digest()
            hits = sum(i in allow for i in ids)
            if hits != r["forbidden_count"] or len(ids) != r["completion_tokens"]:
                raise ValueError("raw token/forbidden count mismatch")
            if r["seed"] != meta["seed_base"] + r["prompt_idx"] * meta["samples"] + r["sample"]:
                raise ValueError("request seed mismatch")
            rows.append(r)
    if not rows:
        return result
    keys = [(r["prompt_idx"], r["sample"]) for r in rows]
    if len(set(keys)) != len(rows) or set(keys) - expected:
        raise ValueError("unexpected prompt/sample records")
    ok = [r for r in rows if r["error"] is None and r["status"] == 200]
    last = max(rows, key=lambda r: r["t_end"])
    start, end = summary["t_start"], last["t_end"]
    wall = end - start
    if wall <= 0 or any(r["t_start"] < start or r["t_end"] < r["t_start"] for r in rows):
        raise ValueError("inconsistent request timestamps")
    first_end = min(r["t_end"] for r in rows)
    for r in ok:
        if not r["t_start"] <= r["t_first"] <= r["t_end"]:
            raise ValueError("inconsistent first token timestamp")
        if not math.isclose(r["t_first"] - r["t_start"], r["ttft"], abs_tol=1e-6):
            raise ValueError("inconsistent client TTFT")
    tokens = sum(r["completion_tokens"] for r in ok)
    hits = sum(r["forbidden_count"] for r in rows)
    if not (
        math.isclose(wall, summary["wall_s"], abs_tol=1e-6)
        and (len(rows), len(ok), tokens, hits)
        == (
            summary["n_requests"],
            summary["n_ok"],
            summary["total_tokens"],
            summary["forbidden_token_count"],
        )
    ):
        raise ValueError("request records disagree with client summary")
    mask = meta["mask"]
    if mask != summary["mask"] or directory.name.rsplit("-", 1)[-1] != mask:
        raise ValueError("mask label mismatch")
    mask_ok = mask == "off" or hits == 0
    gate = len(ok) == len(expected) and mask_ok
    if gate != summary["passed"]:
        raise ValueError("request evidence disagrees with client gate")
    counts = increments(prom(directory / "before.prom"), prom(directory / "after.prom"))

    def server_seconds(field):
        values = [r["engine_metrics"].get(field) for r in ok if r["engine_metrics"]]
        return [v / 1000 for v in values if isinstance(v, (float, int)) and v >= 0]

    # vLLM 0.28.0's PerRequestTimingMetrics uses milliseconds for all three fields.
    queues = server_seconds("queue_time_ms")
    result.update(
        state="complete",
        passed=result["passed_probe"] and gate,
        mask=mask,
        input_identity=hashlib.sha256(
            json.dumps([meta[k] for k in MATCH], separators=(",", ":")).encode()
        ).hexdigest(),
        job=meta["job_id"],
        n_expected=len(expected),
        n_records=len(rows),
        n_ok=len(ok),
        forbidden_tokens=hits,
        requests_with_forbidden=sum(bool(r["forbidden_count"]) for r in rows),
        group_s=wall,
        generated_tokens=tokens,
        tokens_per_s=tokens / wall,
        output_lengths=spread([r["completion_tokens"] for r in ok]),
        finish_reasons=dict(Counter(r["finish_reason"] for r in ok)),
        ttft_s=spread([r["ttft"] for r in ok]),
        engine_queue_time_s=spread(queues),
        n_with_engine_queue_time=len(queues),
        server_ttft_s=spread(server_seconds("time_to_first_token_ms")),
        server_generation_s=spread(server_seconds("generation_time_ms")),
        last_server_queue_s=(
            last["engine_metrics"]["queue_time_ms"] / 1000
            if last.get("engine_metrics")
            and last["engine_metrics"].get("queue_time_ms") is not None
            else None
        ),
        n_with_any_engine_metrics=sum(bool(r["engine_metrics"]) for r in ok),
        first_client_completion_s=first_end - start,
        requests_streaming_before_first_completion=sum(
            r["t_first"] is not None and r["t_first"] <= first_end for r in rows
        ),
        last=dict(
            prompt_idx=last["prompt_idx"],
            sample=last["sample"],
            tokens=last["completion_tokens"],
            error=last["error"] is not None,
            ttft_s=last["ttft"],
            generation_s=last["t_end"] - last["t_first"] if last["t_first"] is not None else None,
            dispatched_after_start_s=last["t_start"] - start,
        ),
        counter_deltas_by_engine=counts,
        scheduler=scheduler(directory.parent / "scheduler.jsonl", start, end, first_end),
    )
    return result


def ratios(first, second, left=None, right=None):
    if not all(r.get("passed") for r in (first, second)):
        return None
    if first["input_identity"] != second["input_identity"]:
        raise ValueError("workload, tokenizer or sampling contract differs between compared cells")
    contrast = dict(
        wall_delta_s=second["group_s"] - first["group_s"],
        wall_ratio=second["group_s"] / first["group_s"],
        throughput_ratio=second["tokens_per_s"] / first["tokens_per_s"],
        output_tokens_ratio=second["generated_tokens"] / first["generated_tokens"],
    )
    if left is not None and right is not None:
        if left.keys() != right.keys():
            raise ValueError("paired cells use different seeds")
        contrast["same_seed_equal_lengths"] = sum(left[k][0] == right[k][0] for k in left)
        contrast["same_seed_identical_outputs"] = sum(left[k][1] == right[k][1] for k in left)
    return contrast


def repeated_effect(pairs):
    """Summarize observed contrast range only when every planned pair completed."""
    if not pairs or any(value is None for value in pairs.values()):
        return None
    return {
        key: spread([value[key] for value in pairs.values()]) for key in next(iter(pairs.values()))
    }


def greedy_pairs(root, plain_reference=None):
    """Compare matched short generations with each backend's own repeat as a control."""
    arms, signatures, source_hashes = {}, set(), {}
    reference_sha = root / "plain-reference.sha256"
    ref_job = None
    required = ("capture.json", "repeat-0.json", "repeat-1.json")
    if reference_sha.exists():
        original = Path((root / "plain-reference.txt").read_text().strip())
        if original.name != "greedy" or original.parent.name != "plain-smoke":
            raise ValueError("unrecognized external plain reference")
        ref_job = original.parents[1].name
        plain_reference = plain_reference or original
        hashes = {name: digest(plain_reference / name) for name in required}
        manifest = [line.split(maxsplit=1) for line in reference_sha.read_text().splitlines()]
        if len(manifest) != 3 or {name: sha for sha, name in manifest} != {
            str(original / name): sha for name, sha in hashes.items()
        }:
            raise ValueError("external plain capture differs from its pinned manifest")
    elif plain_reference is not None:
        raise ValueError("external plain capture has no pinned manifest")
    for label, dirname in (
        ("plain", "plain-smoke"),
        ("snapshot", "snapshot"),
        ("recover", "recover"),
    ):
        d = (
            plain_reference
            if plain_reference is not None and label == "plain"
            else root / dirname / "greedy"
        )
        files = [d / name for name in required]
        source_hashes[label] = {p.name: digest(p) for p in files if p.is_file()}
        if len(source_hashes[label]) != len(files):
            continue
        meta = read(d / "capture.json")
        signatures.add(
            json.dumps(
                [
                    meta[k]
                    for k in (
                        "round",
                        "prompts_sha256",
                        "target_config_sha256",
                        "tokenizer_sha256",
                        "sampling",
                    )
                ],
                sort_keys=True,
            )
        )
        arms[label] = [read(p) for p in files[1:]]
    if len(signatures) > 1:
        raise ValueError("unmatched greedy targets, sampling or prompts")

    def pair(a, b):
        if len(a) != 16 or [r["idx"] for r in a] != [r["idx"] for r in b]:
            raise ValueError("expected sixteen matched greedy prompts")
        divergences = []
        for i, left in enumerate(a):
            right = b[i]
            size = min(len(left["ids"]), len(right["ids"]))
            first = next((j for j in range(size) if left["ids"][j] != right["ids"][j]), size)
            if first == size and len(left["ids"]) == len(right["ids"]):
                continue
            item = {"prompt_idx": left["idx"], "first_differing_token_position": first}
            for name, row in (("left", left), ("right", right)):
                scores = (
                    sorted(row["top_logp"][first].values(), reverse=True)
                    if first < len(row["ids"])
                    else []
                )
                item[name + "_top_two_logp_gap"] = (
                    scores[0] - scores[1] if len(scores) > 1 else None
                )
            divergences.append(item)
        return dict(
            prompt_pairs=len(a), exact_agreements=len(a) - len(divergences), divergences=divergences
        )

    within = {k: pair(reps[0], reps[1]) for k, reps in arms.items()}
    across = {}
    for left, right in (("plain", "snapshot"), ("plain", "recover"), ("snapshot", "recover")):
        if left in arms and right in arms:
            across[left + "__" + right] = {
                str(i) + "__" + str(j): pair(arms[left][i], arms[right][j])
                for i in range(2)
                for j in range(2)
            }
    return dict(
        external_plain_reference_run=ref_job,
        source_files=source_hashes,
        within_backend=within,
        across_backends=across,
    )


def common_prefix_report(root):
    paths = list(root.glob("diagnostics-*/pairwise-common-prefix.json"))
    if not paths:
        return None
    if len(paths) != 1:
        raise ValueError("multiple common-prefix supplements")
    source = read(paths[0])
    pairs = source.get("pairwise_common_prefix", source)
    fields = (
        "complete_matching_prompts",
        "token_splits",
        "length_only_splits",
        "generated_tokens_left",
        "generated_tokens_right",
        "compared_tokens_on_identical_context",
        "matching_tokens_on_identical_context",
        "splits_with_identical_top_two_sets",
        "splits_with_both_winners_in_other_top_candidates",
    )
    summaries = {}
    for name, row in pairs.items():
        if not re.fullmatch(
            r"(plain|snapshot|recover)-[01] vs (plain|snapshot|recover)-[01]", name
        ):
            raise ValueError("unexpected common-prefix pairing")
        if not all(type(row.get(k)) is int and row[k] >= 0 for k in fields):
            raise ValueError("unexpected common-prefix measurement")
        summaries[name] = {k: row[k] for k in fields}
    return dict(file=str(paths[0].relative_to(root)), sha256=digest(paths[0]), pairs=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("new_output", type=Path)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument(
        "--plain-reference", type=Path, help="alternate copy of the pinned plain capture"
    )
    args = parser.parse_args()
    arms = MODES[args.mode]
    deployments, commands, signatures = {}, {}, {}
    run_files = (
        "image.sha256",
        "target.sha256",
        "drafter.sha256",
        "environment.toml",
        "launch.txt",
        "applied-overlay.sha256",
        "inputs.sha256",
        "launch.sha256",
        "arm-status.txt",
        "plain-reference.sha256",
    )
    result = dict(
        mode=args.mode,
        deployments=deployments,
        run_files={f: digest(args.run / f) for f in run_files if (args.run / f).is_file()},
    )
    launch = args.run / "launch.txt"
    if launch.is_file():
        fields = dict(line.split("=", 1) for line in launch.read_text().splitlines() if "=" in line)
        result["launch"] = {
            k: fields[k] for k in ("job", "commit", "branch", "node") if k in fields
        }
    image = args.run / "image.sha256"
    if image.is_file() and image.stat().st_size:
        image_hash = image.read_text().split()[0]
        if not re.fullmatch(r"[0-9a-f]{64}", image_hash):
            raise ValueError("invalid recorded image digest")
        result["image_sha256"] = image_hash
    greedy = args.run / "greedy-comparison"
    if greedy.is_file():
        raw = read(greedy)
        result["greedy"] = {
            "sha256": digest(greedy),
            "passed": raw["greedy_passed"],
            "reference": raw["reference"],
            "arms": {
                arm: {
                    "divergences_vs_reference": len(data["first_divergences"]),
                    "max_common_prefix_selected_logp_delta": data[
                        "max_common_prefix_selected_logp_delta"
                    ],
                    "max_within_arm_repeat_logp_delta": data["max_within_arm_repeat_logp_delta"],
                    "accepted_prefix_hist": data["accepted_prefix_hist"],
                    "all_drafts_three_tokens": data["all_drafts_three_tokens"],
                }
                for arm, data in raw["arms"].items()
            },
        }
    for arm, names in arms.items():
        directory = args.run / arm
        signatures[arm] = {name: {} for name in names}
        cells = {name: load_cell(directory / name, signatures[arm][name]) for name in names}
        arm_files = (
            "serve-command.sh",
            "serve.log",
            "scheduler.jsonl",
            "runtime.txt",
            "layout.json",
            "runner-verification.txt",
            "serve-environment.txt",
            "gpu.csv",
        )
        data = dict(
            cells=cells,
            files={f: digest(directory / f) for f in arm_files if (directory / f).is_file()},
        )
        runner = {"v2_worker_marker": False, "legacy_gpu_model_runner_loaded_model": False}
        data["whole_deployment_log_by_engine"] = serving_log(directory / "serve.log", runner)
        data["runner_log_evidence"] = runner
        data["whole_deployment_device_memory_peak_mib"] = device_memory(directory / "gpu.csv")
        deployments[arm] = data
        if (directory / "serve-command.sh").is_file():
            cmd = shlex.split((directory / "serve-command.sh").read_text())
            commands[arm] = cmd
            flag = "--kv-cache-memory-bytes"
            data["explicit_kv_cache_memory_bytes"] = (
                int(cmd[cmd.index(flag) + 1]) if flag in cmd else None
            )
        masked = [name for name in names if name.endswith("-on")]
        if len(masked) == 2:
            first, second = masked
            data["same_mode_repeat"] = ratios(
                cells[first], cells[second], signatures[arm][first], signatures[arm][second]
            )
        if "2-off" in names:
            data["masked_vs_unmasked"] = {
                name: ratios(
                    cells["2-off"], cells[name], signatures[arm]["2-off"], signatures[arm][name]
                )
                for name in ("1-on", "3-on")
            }
            data["masked_bracket_range"] = repeated_effect(data["masked_vs_unmasked"])
    if args.mode == "replay":
        result["greedy_pairwise"] = greedy_pairs(args.run, args.plain_reference)
        result["common_prefix_supplement"] = common_prefix_report(args.run)
        result["matched_commands_and_bytes"] = bool(
            set(commands) == set(arms)
            and "--use-replayssm" in commands["recover"]
            and "--use-replayssm" not in commands["snapshot"]
            and commands["snapshot"]
            == [arg for arg in commands["recover"] if arg != "--use-replayssm"]
            and deployments["snapshot"].get("explicit_kv_cache_memory_bytes") is not None
        )
        if result["matched_commands_and_bytes"]:
            base, alt = (deployments[a]["cells"] for a in ("snapshot", "recover"))
            result["compact_vs_snapshot"] = {
                k: ratios(base[k], alt[k], signatures["snapshot"][k], signatures["recover"][k])
                for k in arms["snapshot"]
            }
            result["compact_vs_snapshot_range"] = repeated_effect(result["compact_vs_snapshot"])
    else:
        plain_name = "plain-v2" if args.mode == "runner-control" else "plain"
        plain, spec = (deployments[a]["cells"] for a in (plain_name, "dspark-k3"))
        result["snapshot_vs_plain"] = {
            k: ratios(plain[k], spec[k], signatures[plain_name][k], signatures["dspark-k3"][k])
            for k in arms["dspark-k3"]
        }
    args.new_output.parent.mkdir(parents=True, exist_ok=True)
    with args.new_output.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
