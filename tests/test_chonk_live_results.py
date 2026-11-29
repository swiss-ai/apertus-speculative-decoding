"""Exercise Chonk reduction against a small synthetic stream and scheduler samples."""

import json
import runpy
import sys
from pathlib import Path

import pytest

REDUCE = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "experiments/chonk-rollout/reduce_live.py")
)


def write_json(path, value):
    path.write_text(json.dumps(value))


def write_group(directory):
    directory.mkdir(parents=True)
    prompts = list(range(16))
    forbidden = list(range(120))
    metadata = dict(
        client_sha256="client",
        prompts_sha256="prompts",
        tokenizer_sha256="tokenizer",
        round=6,
        samples=16,
        seed_base=5,
        context=16384,
        temperature=1.0,
        top_p=1.0,
        stop_token_ids=[12],
        prompts=prompts,
        forbidden_ids=forbidden,
        job_id="test",
        mask="on",
    )
    write_json(directory / "metadata.json", metadata)
    write_json(directory / "probes.json", {"passed": True})
    write_json(
        directory / "summary.json",
        dict(
            t_start=0,
            wall_s=11,
            n_requests=256,
            n_ok=256,
            total_tokens=256,
            forbidden_token_count=0,
            mask="on",
            passed=True,
        ),
    )
    with (directory / "requests.jsonl").open("w") as f:
        for p in prompts:
            for i in range(16):
                first = 1 if p == 0 else 8
                record = dict(
                    output_ids=[12345],
                    completion_tokens=1,
                    forbidden_count=0,
                    prompt_idx=p,
                    sample=i,
                    seed=5 + p * 16 + i,
                    status=200,
                    error=None,
                    t_start=0.1,
                    t_first=first,
                    ttft=first - 0.1,
                    t_end=(11 if i == 15 and p == 15 else first + 2),
                    finish_reason="stop",
                    engine_metrics={"queue_time_ms": 83.0} if i == 15 and p == 15 else None,
                )
                f.write(json.dumps(record) + "\n")
    for f, val in (("before.prom", 4), ("after.prom", 9)):
        (directory / f).write_text('vllm:num_preemptions_total{engine="0"} ' + str(val) + "\n")
    with (directory.parent / "scheduler.jsonl").open("w") as f:
        for start, end, running in ((1, 2, 32), (2, 4, 64), (9, 10, 8), (11, 12, 99)):
            only = [
                ["vllm:num_requests_running", {"engine": "0"}, running],
                ["vllm:num_requests_waiting", {"engine": "0"}, 256 - running],
            ]
            f.write(json.dumps(dict(start=start, end=end, gauges=only)) + "\n")


def test_scores_partial_overlap_and_protects_request_ids(tmp_path):
    cell = tmp_path / "arm" / "1-on"
    write_group(cell)
    result = REDUCE["load_cell"](cell)
    assert result["passed"] and result["n_ok"] == 256
    assert result["last"]["prompt_idx"] == result["last"]["sample"] == 15
    assert result["last"]["generation_s"] == 3
    assert result["requests_streaming_before_first_completion"] == 16
    assert result["scheduler"]["max_sampled_total_running_before_first_client_completion"] == 32
    assert result["scheduler"]["observed_max_by_engine"]["0"]["num_requests_running"] == 64
    assert result["scheduler"]["four_engine_drain"] is None
    assert result["n_with_engine_queue_time"] == 1
    assert result["engine_queue_time_s"]["median"] == result["last_server_queue_s"] == 0.083
    assert result["counter_deltas_by_engine"]["0"]["vllm:num_preemptions_total"] == 5
    assert "12345" not in json.dumps(result)
    bad = json.loads((cell / "summary.json").read_text())
    bad["forbidden_token_count"] = 1
    write_json(cell / "summary.json", bad)
    with pytest.raises(ValueError, match="disagree"):
        REDUCE["load_cell"](cell)


def test_drain_timing_starts_the_empty_streak_after_last_queue_reappearance(tmp_path):
    path = tmp_path / "scheduler.jsonl"
    with path.open("w") as f:
        for t, active, queued in [(1, 8, 0), (2, 4, 4), (3, 4, 0), (4, 1, 0), (5, 0, 0)]:
            metrics = [("num_requests_running", active), ("num_requests_waiting", queued)]
            gauges = [
                ["vllm:" + key, {"engine": str(rank)}, total if rank == 2 else 0]
                for key, total in metrics
                for rank in range(4)
            ]
            f.write(json.dumps({"start": t, "end": t + 0.2, "gauges": gauges}) + "\n")
    result = REDUCE["scheduler"](path, 0, 6, 2)["four_engine_drain"]
    assert result["complete_four_engine_samples"] == 5
    assert result["first_sample_of_final_queue_empty_streak_s"] == pytest.approx(3.1)
    assert result["last_observed_nonempty_queue_s"] == pytest.approx(2.1)
    assert result["running_at_most_one_s"] == pytest.approx(1.5)
    assert result["running_at_most_four_s"] == pytest.approx(3.5)
    assert result["covered_interval_s"] == pytest.approx(4.0)
    assert result["per_engine_active_interval_s"] == pytest.approx(3.0)
    occupancy = result["per_engine_occupancy_s"]
    assert occupancy["any_engine_one_to_four_running_s"] == pytest.approx(2.5)
    assert occupancy["all_nonidle_engines_le_4_with_no_waiting_s"] == pytest.approx(1.5)
    assert occupancy["all_nonidle_engines_le_8_with_no_waiting_s"] == pytest.approx(2.0)


def test_missing_scrapes_do_not_contribute_to_duration_or_empty_streak():
    active = (1, 0, 0, 0)
    samples = [(1, active, 0), (2, None, None), (3, active, 0), (4, active, 0), (10, active, 0)]
    result = REDUCE["drain_timing"](samples, 0, 12)
    assert result["covered_interval_s"] == result["running_at_most_one_s"] == 1
    assert result["first_sample_of_final_queue_empty_streak_s"] == 10
    result = REDUCE["drain_timing"](samples + [(11, None, None)], 0, 12)
    assert result["first_sample_of_final_queue_empty_streak_s"] is None


def test_per_engine_counts_distinguish_a_partly_empty_replica_from_a_drained_node():
    result = REDUCE["drain_timing"]([(1, (4, 4, 3, 4), 0), (2, (20, 4, 0, 0), 0)], 0, 3)
    assert result["running_at_most_four_s"] == 0
    assert result["per_engine_occupancy_s"]["any_engine_one_to_four_running_s"] == 1
    assert result["per_engine_occupancy_s"]["all_nonidle_engines_le_4_with_no_waiting_s"] == 0.5


def test_incomplete_and_mismatched_cells_cannot_support_comparison(tmp_path):
    assert REDUCE["load_cell"](tmp_path)["state"] == "incomplete"
    assert REDUCE["ratios"]({"passed": False}, {"passed": True}) is None
    assert REDUCE["repeated_effect"]({"first": None}) is None
    with pytest.raises(ValueError, match="differs"):
        REDUCE["ratios"](
            {"passed": True, "input_identity": "a"}, {"passed": True, "input_identity": "b"}
        )


def test_runner_control_pairs_only_the_same_node_masked_measurements(tmp_path, monkeypatch):
    run = tmp_path / "deployment"
    for arm in ("plain-v2", "dspark-k3"):
        write_group(run / arm / "1-on")
        (run / arm / "serve.log").write_text("gpu_worker.py:396] Using V2 Model Runner\n")
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys, "argv", ["reduce_live", str(run), str(output), "--mode", "runner-control"]
    )
    REDUCE["main"]()
    report = json.loads(output.read_text())
    assert list(report["snapshot_vs_plain"]) == ["1-on"]
    assert report["snapshot_vs_plain"]["1-on"]["wall_ratio"] == 1
    assert report["deployments"]["plain-v2"]["runner_log_evidence"]["v2_worker_marker"]
    assert "same_mode_repeat" not in report["deployments"]["dspark-k3"]


def test_deployment_gauge_excludes_idle_and_keeps_capacity_separate(tmp_path):
    log = tmp_path / "serve.log"
    log.write_text(
        "(EngineCore_DP1 pid=8) GPU KV cache size: 752,801 tokens\n"
        "Engine 001: speed, Running: 1 reqs, Waiting: 0 reqs\n"
        "Engine 001: speed, Running: 35 reqs, Waiting: 29 reqs\n"
        "Engine 001: speed, Running: 39 reqs, Waiting: 20 reqs\n"
    )
    assert REDUCE["serving_log"](log)["1"] == {
        "gauge_samples": 3,
        "configured_kv_tokens": 752801,
        "peak_running": 39,
        "peak_waiting": 29,
        "first_multi_request_sample": {"running": 35, "waiting": 29},
    }


def test_seeded_sequence_agreement_is_reported_as_counts():
    one = dict(
        passed=True, input_identity="same", group_s=12, generated_tokens=3, tokens_per_s=0.25
    )
    two = dict(
        passed=True, input_identity="same", group_s=10, generated_tokens=3, tokens_per_s=0.30
    )
    comparison = REDUCE["ratios"](
        one, two, {1: (1, b"a"), 2: (2, b"x")}, {1: (1, b"a"), 2: (2, b"y")}
    )
    assert comparison["same_seed_identical_outputs"] == 1
    assert comparison["same_seed_equal_lengths"] == 2
    assert comparison["wall_delta_s"] == -2


def test_device_memory_is_a_sampled_whole_deployment_peak(tmp_path):
    path = tmp_path / "gpu.csv"
    path.write_text(
        "timestamp, index, memory.used [MiB]\n1, 0, 98\n1, 1, 105\n2, 0, 100\n2, 1, N/A\n"
    )
    assert REDUCE["device_memory"](path) == {"0": 100, "1": 105}


def test_common_prefix_supplement_keeps_numeric_comparisons_only(tmp_path):
    folder = tmp_path / "diagnostics-abc"
    folder.mkdir()
    fields = {
        "complete_matching_prompts": 8,
        "token_splits": 8,
        "length_only_splits": 0,
        "generated_tokens_left": 1024,
        "generated_tokens_right": 1024,
        "compared_tokens_on_identical_context": 872,
        "matching_tokens_on_identical_context": 864,
        "splits_with_identical_top_two_sets": 8,
        "splits_with_both_winners_in_other_top_candidates": 8,
    }
    pair = "snapshot-0 vs recover-0"
    write_json(folder / "pairwise-common-prefix.json", {pair: dict(fields, ids=[12345])})
    assert REDUCE["common_prefix_report"](tmp_path)["pairs"] == {pair: fields}


def test_greedy_compares_each_backend_to_itself_and_to_every_other_repeat(tmp_path):
    for name in ("plain-smoke", "snapshot", "recover"):
        d = tmp_path / name / "greedy"
        d.mkdir(parents=True)
        write_json(
            d / "capture.json",
            dict(
                round=6,
                prompts_sha256="p",
                target_config_sha256="c",
                tokenizer_sha256="t",
                sampling={"temperature": 0},
            ),
        )
        for rep in range(2):
            rows = [
                dict(
                    idx=i,
                    ids=[int(name == "recover" or rep > 0 and i == 3)],
                    top_logp=[{"X": -0.08, "Y": -0.11}],
                )
                for i in range(16)
            ]
            write_json(d / f"repeat-{rep}.json", rows)
    result = REDUCE["greedy_pairs"](tmp_path)
    assert result["within_backend"]["plain"]["exact_agreements"] == 15
    assert result["within_backend"]["recover"]["exact_agreements"] == 16
    assert result["across_backends"]["snapshot__recover"]["0__0"]["exact_agreements"] == 0
    assert result["across_backends"]["snapshot__recover"]["1__1"]["exact_agreements"] == 1
    assert result["within_backend"]["plain"]["divergences"][0][
        "left_top_two_logp_gap"
    ] == pytest.approx(0.03)
    assert '"X"' not in json.dumps(result)

    reference = tmp_path / "plain-smoke" / "greedy"
    new_run = tmp_path / "recover-run"
    new_run.mkdir()
    archived_reference = Path("/scratch/run-17/plain-smoke/greedy")
    (new_run / "plain-reference.txt").write_text(str(archived_reference))
    (new_run / "plain-reference.sha256").write_text(
        "".join(
            f"{REDUCE['digest'](f)}  {archived_reference / f.name}\n"
            for f in reference.glob("*.json")
        )
    )
    relocated = REDUCE["greedy_pairs"](new_run, reference)
    assert relocated["external_plain_reference_run"] == "run-17"
    assert relocated["within_backend"]["plain"] == result["within_backend"]["plain"]
    (reference / "capture.json").write_text("{}")
    with pytest.raises(ValueError, match="pinned manifest"):
        REDUCE["greedy_pairs"](new_run, reference)
