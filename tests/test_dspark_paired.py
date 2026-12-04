from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from apertus_bench.client import RequestMeasurement
from apertus_bench.dspark_paired import (
    BLOCKS,
    HEADS,
    LOADS,
    MODES,
    matrix,
    read_json,
    selection_key,
    write_json,
)
from apertus_bench.dspark_paired_report import MATCH_METADATA, project, report, select
from apertus_bench.dspark_paired_timing import (
    CounterCheck,
    request_artifact,
    request_quality,
)
from apertus_bench.workloads import file_sha256


def test_matrix_pairs_cell_sets_and_counterbalances_arms():
    blocks = [matrix("8b", "screen", block) for block in (1, 2)]
    order = [[(d["arm"], d["k"]) for d in deployments] for deployments in blocks]
    assert order[0] == list(reversed(order[1]))

    selection = {
        "size": "8b",
        "complete": True,
        "selected": {
            selection_key(head, mode, load): (3 if mode == "on" else 7)
            for head in HEADS["8b"]
            for mode in MODES
            for load in LOADS
        },
    }
    observed = Counter()
    for part in range(1, 5):
        comparison = matrix("8b", "confirm", 1, selection, part, 4)
        baseline = next(d for d in comparison if d["arm"] == "plain")
        for deployment in comparison:
            for cell in deployment["cells"]:
                assert cell in baseline["cells"]
                assert cell["requests"] >= 2 * cell["concurrency"]
                assert cell["requests"] % 24 == 0
                assert cell["max_tokens"] in (2048, 4096)
                if cell["concurrency"] == 128 and deployment["arm"] != "plain":
                    assert deployment["k"] == 3
                observed[deployment["arm"], cell["id"]] += 1
    assert len(observed) == 3 * (6 * 2 * 2 + 2 * 2 * 2 * 3 + 2 * 2)
    assert set(observed.values()) == {1}


def test_apertus_decoding_and_error_privacy():
    args = dict(
        request_index=0,
        prompt_id="gsm",
        workload="math-gsm8k",
        success=True,
        status_code=200,
        e2e_ms=5,
        ttft_ms=1,
        tpot_ms=2,
        finish_reason="stop",
    )
    result = RequestMeasurement(
        **args,
        final_output=r"<|inner_prefix|>reasoning 45<|inner_suffix|>\boxed{42}<|eot_id|>",
    )
    assert request_quality(result, "on", {"gsm": "42"}) == {
        "final_present": True,
        "completed_final_answer": True,
        "truncated": False,
        "gsm8k_answer_extracted": True,
        "gsm8k_correct": True,
    }
    result.finish_reason = "length"
    result.final_output = "<|inner_prefix|>reasoning 45"
    assert request_quality(result, "on", {"gsm": "42"})["final_present"] is False
    result.error = "RuntimeError: HTTP request body with private text"
    assert request_artifact(result)["error"] == "RuntimeError"
    assert request_artifact(result)["final_output"] is None


def test_counter_check_detects_disappearance():
    check = CounterCheck("model")
    counter = "vllm:generation_tokens_total"
    check.observe(f'{counter}{{model_name="model",engine="0"}} 60\n')
    check.observe(f'{counter}{{model_name="model",engine="1"}} 65\n')
    assert check.resets == {counter}


def fixture_cells(
    root: Path, size: str, stage: str, selection_path: Path | None = None, partitions: int = 1
):
    selection = read_json(selection_path) if selection_path else None
    selection_digest = file_sha256(selection_path) if selection_path else None
    for block in range(1, BLOCKS[stage] + 1):
        for part in range(1, partitions + 1):
            for deployment in matrix(size, stage, block, selection, part, partitions):
                arm, k = deployment["arm"], deployment["k"]
                for cell in deployment["cells"]:
                    meta = dict.fromkeys(MATCH_METADATA) | {
                        "size": size,
                        "stage": stage,
                        "block": block,
                        "partition": part,
                        "partitions": partitions,
                        "arm": arm,
                        "k": k,
                        "cell": cell,
                        "corpus_sha256": "frozen",
                        "selection_sha256": selection_digest,
                        "extra": {
                            "target_model": "model",
                            "target_revision": "frozen",
                            "target_tensor_parallel_size": "1",
                            "physical_gpu": str(block % 4),
                            "node": str(block),
                            "slurm_job_id": f"{block}-{part}",
                            "deployment_id": f"{block}-{part}-{arm}-{k}",
                        },
                    }
                    latency = {"p50": 1, "p95": 2}
                    active = arm != "plain"
                    rate = (
                        100 if arm == "plain" else 160 if k == 7 and cell["mode"] == "off" else 140
                    )
                    summary = {
                        "requests": {
                            "attempted": cell["requests"],
                            "success_rate": 1,
                            "requests_per_second": 5,
                        },
                        "tokens": {"output_tokens_per_second": rate},
                        "warmup": {
                            "requests": cell["warmup_requests"],
                            "failed": 0,
                            "wall_seconds": 2,
                        },
                        "speculative_decoding": {
                            "drafts": int(active),
                            "draft_tokens": int(active),
                        },
                        "client": {},
                        "load": {},
                        "quality": {
                            "completion_rate": 1,
                            "truncation_rate": 0,
                            "gsm8k_accuracy": 0.85,
                        },
                        "latency_ms": {"ttft": latency, "tpot": latency, "e2e": latency},
                        "valid": True,
                        "wall_seconds": 3,
                        "full_cell_wall_seconds": 6,
                    }
                    out = root / f"{block}/{part}/{arm}-{k}/cells/{cell['id']}"
                    out.mkdir(parents=True)
                    write_json(out / "metadata.json", meta)
                    write_json(out / "summary.json", summary)


def test_selection_projection_and_confirmation(tmp_path):
    screen, confirm = [tmp_path / stage for stage in ("screen", "confirm")]
    selected, forecast, reported = [tmp_path / f"{name}.json" for name in ("k", "plan", "out")]
    fixture_cells(screen, "8b", "screen")
    select(SimpleNamespace(root=screen, size=None, out=selected))
    selection = read_json(selected)
    assert selection["complete"]
    assert selection["selected"]["think-off/off/c32"] == 7
    assert selection["selected"]["think-off/on/c32"] == 3
    project(
        SimpleNamespace(
            root=screen,
            size=None,
            selection=selected,
            out=forecast,
            hour_budget=10.5,
            launch_overhead_seconds=1200,
        )
    )
    assert read_json(forecast)["recommended_partitions"] == 1

    fixture_cells(confirm, "8b", "confirm", selected, partitions=2)
    report(SimpleNamespace(root=confirm, size=None, selection=selected, out=reported))
    results = read_json(reported)
    assert results["complete"]
    assert len(results["sampling"]) == 2 * 2 * 2 * 3
    paired = results["rows"][0]
    assert paired["speedup_geomean"] == pytest.approx(1.6)
    assert paired["bootstrap_95"] == pytest.approx([1.6, 1.6])
    assert len(paired["pairs"]) == 5
    specialist = next(row for row in results["rows"] if row["denominator_arm"] == "think-on")
    assert (
        specialist["pairs"][0]["denominator"]["deployment_id"]
        != specialist["pairs"][0]["numerator"]["deployment_id"]
    )
    assert specialist["speedup_geomean"] == 1


def test_matched_heads_share_reference_depths_and_all_heldout_cells():
    choices = {f"think-off/{m}/c{n}": k for m in ("off", "on") for n, k in [(1, 7), (32, 3)]}
    reference = {"size": "70b", "complete": True, "selected": choices}
    for block in (1, 2):
        seen = Counter()
        for part in (1, 2):
            grid = matrix("70b", "matched", block, reference, part, 2)
            for deploy in grid:
                for cell in deploy["cells"]:
                    arm = deploy["arm"]
                    depth = choices[f"think-off/{cell['mode']}/c{cell['concurrency']}"]
                    assert deploy["k"] == (0 if arm == "plain" else depth)
                    assert cell["requests"] % 24 == 0
                    seen[arm, cell["id"]] += 1
        assert len(seen) == 4 * 24
        assert set(seen.values()) == {1}


def test_matched_report_binds_checkpoints_and_correctness_to_same_node_pairs(tmp_path):
    import runpy

    folder = Path(__file__).resolve().parents[1] / "experiments/system-70b/dspark-paired"
    summarize = runpy.run_path(str(folder / "report-matched.py"))["summarize"]
    old = runpy.run_path(str(folder.parent / "dspark-kgrid/run-block.py"))[
        "DRAFTER_CHECKPOINT_SHA256"
    ]
    pin_path = tmp_path / "candidate-heads.json"
    pins = {}
    for arm in ("on-only", "mixed"):
        receipt = tmp_path / "training" / arm / "training-receipt.json"
        receipt.parent.mkdir(parents=True)
        training = {"arm": arm, "supervised_tokens": 10}
        write_json(receipt, training)
        pins[arm] = {
            "checkpoint_sha256": arm,
            "training_receipt_sha256": file_sha256(receipt),
            "training": training,
        }
    write_json(pin_path, pins)
    selection = tmp_path / "selection.json"
    write_json(
        selection,
        {
            "size": "70b",
            "complete": True,
            "corpus_sha256": "frozen",
            "selected": {
                f"think-off/{m}/c{c}": k for m in ("on", "off") for c, k in [(1, 7), (32, 3)]
            },
        },
    )
    root = tmp_path / "matched"
    fixture_cells(root, "70b", "matched", selection)
    for block in (1, 2):
        folder = root / f"block-{block}/partition-1"
        folder.parent.mkdir()
        (root / str(block) / "1").rename(folder)
        gate_rows = {}
        for path in folder.rglob("metadata.json"):
            m = read_json(path)
            arm, k, mode = m["arm"], m["k"], m["cell"]["mode"]
            m["extra"]["candidate_heads_sha256"] = file_sha256(pin_path)
            if arm != "plain":
                m["extra"]["checkpoint_sha256"] = old if arm == "think-off" else arm
                gate_rows[arm, k, mode] = {
                    "arm": arm,
                    "k": k,
                    "mode": mode,
                    "deployment_id": m["extra"]["deployment_id"],
                    "plain_deployment_id": f"{block}-1-plain-0",
                    "passed": not (block == 2 and arm == "mixed" and mode == "off"),
                }
            path.write_text(json.dumps(m))
        write_json(folder / "correctness.json", {"gates": list(gate_rows.values())})
        write_json(
            folder / "allocation-status.json", {"timing_valid": True, "runtime_passed": True}
        )
    result = summarize(tmp_path, selection)
    assert len(result["pairs"]) == 2 * 24 * 6
    assert len(result["summary"]) == 24
    for group in result["summary"]:
        expected = group["numerator"] != "mixed" or group["mode"] != "off"
        assert group["all_correctness_gates_passed"] == expected
    path = next(root.glob("block-1/partition-1/mixed-*/cells/*/metadata.json"))
    changed = read_json(path)
    changed["extra"]["checkpoint_sha256"] = old
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="wrong mixed checkpoint"):
        summarize(tmp_path, selection)
