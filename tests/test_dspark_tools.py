import importlib
from pathlib import Path

import pytest

HERE = Path(__file__).parents[1] / "experiments/system-8b/dspark-tools"


@pytest.fixture
def smoke(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    return importlib.import_module("smoke")


def test_probes_and_classification(smoke):
    assert set(smoke.probes()) == {
        "auto",
        "empty",
        "default",
        "missing-description",
        "continuation",
        "required",
        "named",
    }
    history, _, _ = smoke.probes()["continuation"]
    assert history[-1]["tool_call_id"] == history[-2]["tool_calls"][0]["id"]
    assert smoke.classify(history[-2]["tool_calls"])
    assert not smoke.classify([])
    assert not smoke.classify([{"id": "a", "function": {"name": smoke.NAME, "arguments": "[]"}}])


def test_arms_match_runtime(smoke):
    paired = smoke.paired
    assert set(paired.ARMS) == {("plain", 0)} | {
        (head, k) for head in ("think-on", "think-off") for k in (3, 7)
    }
    for head, k in paired.ARMS:
        argv = paired.serve_command(head, k, 123)
        assert argv[argv.index("--tensor-parallel-size") + 1] == "1"
        assert ("--speculative-config" in argv) == bool(k)


def test_screen_independence_and_argument_types(smoke):
    evaluation = importlib.import_module("evaluation")
    rows = list(evaluation.synthetic(160))
    ids = {task["id"] for _, task, _ in rows}
    assert len(ids) == 160 and all(key.startswith("pilot_") for key in ids)
    assert sum(len(truth) for _, _, truth in rows) == 200
    assert evaluation.valid_args("{}")
    assert not any(evaluation.valid_args(val) for val in ("[", "42", "[]", None, "null"))


def test_counterbalance_and_speculation(smoke):
    campaign = importlib.import_module("campaign")
    timing = importlib.import_module("timing")
    for block in (1, 3, 5, 7):
        assert campaign.schedule(block) == campaign.schedule(block + 1)[::-1]
    spec = dict(
        drafts=10,
        draft_tokens=30,
        accepted_tokens=11,
        acceptance_rate_per_position={"0": 0.7, "1": 0.3, "2": 0.1},
    )
    assert timing.counters_ok(spec, 3)
    assert not timing.counters_ok(spec, 7)
    assert not timing.counters_ok(spec, 0)
    assert not timing.counters_ok({**spec, "accepted_tokens": 12}, 3)


def test_correct_rate_keeps_failed_and_partial_calls_in_time(smoke):
    timing = importlib.import_module("timing")
    rows = [
        dict(
            id=str(i),
            success=i != 2,
            status=200 if i != 2 else 500,
            finish="tool_calls",
            completion_tokens=6,
            prompt_tokens=20,
            e2e_ms=30,
            ttft_ms=5,
            tpot_ms=5,
            calls=i + 1,
        )
        for i in range(3)
    ]
    scores = {r["id"]: dict(correct=True, required=2, malformed=False) for r in rows}
    stats = timing.summary(rows, scores, dict(seconds=4, counters_ok=True), True)
    assert stats["correct_calls_s"] == 0.5
    assert stats["requests_s"] == 0.75
    assert not stats["reliable"]


def test_screen_length_tie_rule(smoke):
    select = importlib.import_module("select_lengths").select
    assert select({3: 95, 7: 100}) == 3
    assert select({3: 94.99, 7: 100}) == 7


def test_partitioning_keeps_one_full_pass_per_allocation(smoke):
    campaign = importlib.import_module("campaign")
    keys = list(range(2501))
    parts = campaign.partitions(keys, 1)
    assert list(map(len, parts)) == [626, 625, 625, 625]
    assert sorted(sum(parts, [])) == keys
    assert campaign.partitions(keys, 1) == parts != campaign.partitions(keys, 2)


def test_paired_release_thresholds(smoke):
    inference = importlib.import_module("inference")
    with pytest.raises(ValueError):
        inference.performance_interval([1.2] * 7)
    above = inference.performance_interval([1.11] * 8)
    close = inference.performance_interval([1.02] * 8)
    assert inference.verdict(above, True, True, True) == "specialist"
    assert inference.verdict(close, True, False, True) == "general"
    assert inference.verdict(above, True, True, False) == "hold"
    assert inference.verdict({**above, "lower": 1}, True, True, True) == "inconclusive"
    assert inference.verdict({**close, "upper": 1.10}, True, True, True) == "inconclusive"


def test_paired_accuracy_keeps_scenario_groups_and_official_weights(smoke):
    pytest.importorskip("numpy")
    inf = importlib.import_module("inference")
    categories = inf.SIMPLE + inf.REST + inf.LIVE + inf.MULTI + inf.EXTRA
    counts = (400, 100, 50, 200, 200, 200, 258, 1053, 16, 24, 200, 200, 200, 200, 240, 884, 16)

    def sample(name):
        return [
            dict(
                id=f"{cat}_{i}",
                category=cat,
                correct=cat in inf.EXTRA
                or (
                    cat in inf.MULTI
                    and (i % 2 == inf.MULTI.index(cat) % 2 if name == inf.NAMES[0] else True)
                ),
            )
            for cat, n in zip(categories, counts, strict=True)
            for i in range(n)
        ]

    data = {name: sample(name) for name in inf.NAMES}
    result = inf.accuracy(data, draws=200)
    gap = result["comparisons"][inf.NAMES[0]][inf.NAMES[1]]
    assert gap["lower"] == pytest.approx(-1 / 6)
    assert gap["delta"] == pytest.approx(-1 / 6)
    assert not gap["passes"]
    data[inf.NAMES[-1]].pop()
    with pytest.raises(ValueError):
        inf.accuracy(data)


def test_export_excludes_decoded_and_unrecognized_data(smoke, monkeypatch, tmp_path):
    import tarfile

    archive = importlib.import_module("archive_job")
    monkeypatch.setenv("SLURM_JOB_ID", "10")
    job = tmp_path / "pilot01"
    job.mkdir()
    (job / "decoded-raw.jsonl").write_text("private")
    (job / "requests.jsonl").write_text('{"id":"simple_java_1","calls":1}\n')
    archive.export(job)
    with tarfile.open(tmp_path / "pilot01.tar.gz") as f:
        assert set(f.getnames()) == {"pilot01/requests.jsonl", "pilot01/SHA256SUMS"}
    with pytest.raises(ValueError):
        archive.check({"output": "private"})
    with pytest.raises(ValueError):
        archive.check({"error": "HTTP error with sensitive details"})


def test_invalid_block_counts_and_duplicate_tasks_fail_closed(smoke):
    inf = importlib.import_module("inference")
    with pytest.raises(ValueError):
        inf.pool_shards([{"id": "duplicate"}] * 2501, [{"n": 626}] + [{"n": 625}] * 3)
    report = importlib.import_module("report")
    with pytest.raises(ValueError):
        report.analyze([], None, {}, None)


def test_schema_order_participates_in_corpus_hash(smoke, tmp_path):
    import json

    ev = importlib.import_module("evaluation")
    fields = {"zip_code": {}, "city": {}}
    ev.dump(tmp_path / "tools.json", fields)
    assert list(json.loads((tmp_path / "tools.json").read_text())) == list(fields)
    assert ev.digest(fields) != ev.digest(dict(reversed(fields.items())))


def test_private_parser_diagnostics_and_errors(smoke, tmp_path):
    timing = importlib.import_module("timing")
    log = tmp_path / "server.log"
    message = "Error extracting tool calls from Apertus response"
    log.write_text(message * 3 + "Error in Apertus streaming tool call extraction")
    assert timing.parser_exceptions(log, len(message)) == {"nonstream": 2, "stream": 1}
    assert (
        timing.error_code("stream completed without usage; token throughput unavailable")
        == "MissingUsage"
    )
    assert timing.error_code("ReadTimeout: private") == "ReadTimeout"
    evaluation = importlib.import_module("evaluation")
    assert (
        evaluation.failure_type({"error": {"error_type": "multi_turn:force_terminated"}})
        == "multi_turn:force_terminated"
    )
    diag = importlib.import_module("smoke_diagnostics")
    calls = [{"function": {"name": "get_temperature", "arguments": '{"city":"Bern"}'}}]
    assert diag.expected("auto", calls)
    assert not diag.expected("empty", calls)
    assert diag.continued("It is 17 degrees")
    assert not diag.continued("-17 degrees")


def test_release_checkpoint_and_transport_accounting(smoke):
    report = importlib.import_module("report")
    assert (
        report.checkpoint("think-on")
        == "1391857cf538f831693f31853b11ef42ac8c4248f7325f3ee251377aad6c4572"
    )
    assert (
        report.checkpoint("think-off")
        == "6b11d196606b1fad792247a2bcd9fe0255ea8bed2bb5463fd88a09092a394315"
    )
    assert report.checkpoint("plain-restart") is None
    rows = [dict(kind="serve", status=200, prompt_tokens=100, completion_tokens=7)] * 98
    assert report.transport_stats(rows + [dict(kind="serve", status=500)] * 2) == (0.98, True)
    assert report.transport_stats(rows + [dict(kind="serve", status=200)])[1] is False


def test_selection_and_runtime_match_every_measurement(smoke, tmp_path, monkeypatch):
    import json

    report = importlib.import_module("report")
    frozen = {
        "selected": {"think-off": {"k": 7}},
        "source_sha256": {"block-1/b1-x/c32/summary.json": "h"},
    }
    frozen["projection"] = {"timed_seconds": 100.0}
    local = {**frozen, "source_sha256": {"/tmp/block-1/b1-x/c32/summary.json": "h"}}
    local["projection"] = {"timed_seconds": 100.000000000001}
    monkeypatch.setattr(report, "freeze", lambda _: local)
    pin = {name: report.checkpoint(name) for name in report.RUNTIME["heads"]}
    folders = [tmp_path / name / "current" for name in ("official", "confirm")]

    def record(folder, revision, checkpoints):
        (folder / "runtime-verified.json").write_text(
            json.dumps(dict(campaign_revision=revision, checkpoint_sha256=checkpoints))
        )

    for folder in folders:
        folder.mkdir(parents=True)
        (folder.parent / "selection.json").write_text(json.dumps(frozen))
        record(folder, "same", pin)
    report.verify_selection(tmp_path, folders, frozen)
    with pytest.raises(ValueError, match="reproducible"):
        report.verify_selection(tmp_path, folders, {**frozen, "selected": {}})
    record(folders[1], "other", pin)
    with pytest.raises(ValueError, match="revisions"):
        report.verify_selection(tmp_path, folders, frozen)
    record(folders[1], "same", {})
    with pytest.raises(ValueError, match="checkpoint"):
        report.verify_selection(tmp_path, folders, frozen)
    (folders[1].parent / "selection.json").write_text("{}")
    with pytest.raises(ValueError, match="different frozen"):
        report.verify_selection(tmp_path, folders, frozen)


def test_official_trace_observes_malformed_replies(smoke):
    import httpx

    ev = importlib.import_module("evaluation")
    report = importlib.import_module("report")
    bad = {"function": {"name": "get_temperature"}}
    response = httpx.Response(
        200,
        json={
            "choices": [{"message": {"tool_calls": [bad]}}],
            "usage": {"prompt_tokens": False, "completion_tokens": -1},
        },
    )
    details = ev.response_details(response)
    assert details["malformed"] == 1
    assert response.json()["choices"][0]["message"]["tool_calls"] == [bad]
    assert not report.transport_stats([dict(kind="serve", status=200, **details)])[1]
    for payload in (b"{}", b"invalid", b'{"choices":[]}'):
        assert (
            ev.response_details(httpx.Response(200, content=payload))["error"]
            == "MalformedResponse"
        )


def test_tool_marker_disclosed_as_text_is_separate_from_bad_arguments(smoke):
    import httpx

    ev = importlib.import_module("evaluation")
    diag = importlib.import_module("smoke_diagnostics")
    raw = '<|tools_prefix|>[{"get_temperature":{}}]<|tools_suffix|>'
    assert diag.empty_diagnostics(raw)["expected_payload"]
    assert not diag.empty_diagnostics(raw[:-24])["valid_list"]
    message = {"content": raw}
    row = ev.response_details(httpx.Response(200, json={"choices": [{"message": message}]}))
    assert row["unparsed_marker"] and not row["calls"] and not row["malformed"]


def test_http_and_network_errors_are_disjoint(smoke):
    inf = importlib.import_module("inference")
    rows = [
        dict(status=200),
        dict(status=None, error="ReadTimeout"),
        dict(status=None, error="ConnectError"),
        dict(status=429),
        dict(status=504),
    ]
    assert inf.request_failures(rows) == {
        "http_errors": {"429": 1, "504": 1},
        "timeouts": 1,
        "other_no_response": 1,
    }


def test_forced_choice_summary_exports_types_only(smoke):
    diag = importlib.import_module("smoke_diagnostics")
    calls = [
        {"function": {"name": "get_temperature", "arguments": arg}}
        for arg in ('{"city":"Bern"}', "[]", "invalid")
    ]
    assert diag.argument_types({"tool_calls": calls}) == [
        {"name_ok": True, "argument_type": kind} for kind in ("dict", "list", "invalid_json")
    ]
