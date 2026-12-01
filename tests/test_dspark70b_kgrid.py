"""The 70B k-grid block runner keeps the 8B k-headline design (run-block.py)."""

import importlib.util
import json
from pathlib import Path

from apertus_bench import task_speed
from apertus_bench.node_sweep import build_plan

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results/8b/k-headline/controlled-20261122T172956Z"


def _runner():
    path = ROOT / "experiments/system-70b/dspark-kgrid/run-block.py"
    spec = importlib.util.spec_from_file_location("run_block_70b", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_arm_order_is_the_8b_latin_square():
    runner = _runner()
    arms = ["plain", "dspark-k3", "dspark-k5", "dspark-k7"]
    orders = [[arms[i] for i in runner.arm_order(b, 4)] for b in range(1, 5)]
    for position in range(4):  # every arm takes every position once
        assert sorted(order[position] for order in orders) == sorted(arms)
    # The 8B run's order on GPU slot b-1 (campaign-status.json, by pair).
    statuses = json.loads((REFERENCE / "campaign-status.json").read_text())
    for block, order in enumerate(orders, start=1):
        assert [s["arm"] for s in statuses if s["pair"] == block] == order


def test_engine_argv_differs_from_the_8b_run_only_in_model_tp_and_paths(tmp_path):
    runner = _runner()
    suite = task_speed.load_suite(ROOT / "experiments/task-speed/suite.yaml")
    template = tmp_path / "chat_template.jinja"
    spec = runner.kgrid_spec(suite, tmp_path / "corpus.jsonl", template, [3, 5, 7])
    ours = build_plan(spec, check_heads=False)
    theirs = build_plan(json.loads((REFERENCE / "spec.json").read_text()), check_heads=False)
    assert [a.name for a in ours.arms] == [a.name for a in theirs.arms]
    assert [t.label for t in ours.loadtests] == [t.label for t in theirs.loadtests]
    for a, b in zip(ours.loadtests, theirs.loadtests, strict=True):
        assert (a.concurrencies, a.min_requests, a.requests_per_slot, a.generation) == (
            b.concurrencies, b.min_requests, b.requests_per_slot, b.generation,
        )  # fmt: skip
    pilot = runner.PILOT + "/chat_template.jinja"
    drafter_8b = theirs.arms[1].metadata["dspark_checkpoint"]
    for a, b in zip(ours.arms, theirs.arms, strict=True):
        expected = [
            part.replace("Apertus-v1.5-8B", "Apertus-v1.5-70B")
            .replace(drafter_8b, runner.DRAFTER)
            .replace(pilot, str(template))
            for part in b.serve_argv
        ]
        tp = expected.index("--tensor-parallel-size") + 1
        expected[tp] = "4"
        assert a.serve_argv == expected
        assert a.gpus == 4
    argv = ours.arms[0].serve_argv
    for flag, value in [
        ("--max-model-len", "32768"), ("--gpu-memory-utilization", "0.8"),
        ("--max-num-batched-tokens", "16384"), ("--max-num-seqs", "256"),
        ("--compilation-config.pass_config.fuse_allreduce_rms", "false"),
        ("--tool-call-parser", "apertus"), ("--dtype", "bfloat16"),
    ]:  # fmt: skip
        assert argv[argv.index(flag) + 1] == value
    assert "--no-enable-prefix-caching" in argv


def test_corpus_check_wants_the_8b_prompts():
    runner = _runner()
    reference = json.loads((REFERENCE / "corpus-manifest.json").read_text())
    assert runner.check_corpus(reference, reference)["identical"]
    smoke = {
        **reference,
        "prompts_per_slice": 2,
        "corpus_sha256": "x",
        "slices": {
            "opb": {**reference["slices"]["opb"], "ids": reference["slices"]["opb"]["ids"][:2]}
        },
    }
    check = runner.check_corpus(smoke, reference)
    assert not check["problems"] and not check["full_suite"]
    smoke["slices"]["opb"]["ids"] = reference["slices"]["opb"]["ids"][1:3]
    assert runner.check_corpus(smoke, reference)["problems"]
    changed = {**reference, "corpus_sha256": "x"}
    assert runner.check_corpus(changed, reference)["problems"]
