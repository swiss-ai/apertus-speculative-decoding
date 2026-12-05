import json

import pytest

from apertus_bench.dspark_paired import SAMPLED, SLICES
from apertus_bench.dspark_paired_decision import comparison, gate_index, summarize


def evidence(labels, *, arm="think-on", comparator="plain", mode="off", load=32, ratio=1.2):
    rows, gates = [], {}
    for label in labels:
        pairs = []
        for block in range(1, 6):
            part = labels.index(label) % 2 + 1
            pair = {
                "block": block,
                "partition": part,
                "speedup": ratio,
                "p95_ttft_ratio": 0.9,
                "p95_tpot_ratio": 0.8,
            }
            for side, head, k in (("numerator", arm, 3), ("denominator", comparator, 7)):
                deployment = f"{block}-{part}-{head}"
                pair[side] = {"deployment_id": deployment, "k": k}
                if head != "plain":
                    gates[(deployment, head, mode, block, part, k)] = True
            pairs.append(pair)
        rows.append(
            dict(
                slice=label,
                mode=mode,
                concurrency=load,
                sampler="greedy",
                seed=1,
                numerator_arm=arm,
                denominator_arm=comparator,
                pairs=pairs,
            )
        )
    return rows, gates


def test_incremental_verdict_requires_paired_specialist_and_baseline_gates():
    direct, gates = evidence(SLICES, arm="think-off", comparator="think-on")
    plain, other = evidence(SLICES, arm="think-off")
    gates.update(other)
    general_on, on_gates = evidence(SLICES, mode="on")
    general_off, off_gates = evidence(SLICES, load=1)
    gates.update(on_gates)
    gates.update(off_gates)
    report = {"rows": direct + plain + general_off, "size": "8b", "complete": True}
    assert "general head qualification open" in summarize(report, gates)["specialist_at_c32"]
    report["rows"].extend(general_on)
    assert summarize(report, gates)["specialist_at_c32"].startswith("publish specialist")
    report["complete"] = False
    result = summarize(report, gates)
    assert result["specialist_at_c32"] == "inconclusive"
    assert any(row["effects"] for row in result["comparisons"])
    report["complete"] = True
    gates["3-2-think-on", "think-on", "off", 3, 2, 7] = False
    assert summarize(report, gates)["specialist_at_c32"] == "blocked by greedy correctness"
    gates.pop(("3-2-think-on", "think-on", "off", 3, 2, 7))
    assert summarize(report, gates)["specialist_at_c32"] == "inconclusive"


def test_blocks_are_the_independent_unit_and_missing_slices_preclude_inference():
    rows, gates = evidence(SLICES)
    for row in rows:
        for pair in row["pairs"]:
            pair["speedup"] = 1 + 0.1 * pair["block"]
    args = (gates, "think-on", "plain", "off", 32, SLICES, 1.0)
    report = {"size": "8b", "rows": rows, "complete": True}
    result = comparison(report, *args)
    assert result["median"] == pytest.approx(1.3)
    assert result["interval_95"] == pytest.approx([1.1, 1.5])
    assert len(result["effects"]) == 5
    rows[-1]["pairs"].pop()
    assert comparison(report, *args)["effects"] == []


def test_five_point_decline_in_one_sampled_seed_triggers_70b_review():
    rows, gates = evidence(SAMPLED, arm="think-off", mode="on")
    sampled = []
    for row in rows:
        for seed in (11, 29, 47):
            pairs = []
            for pair in row["pairs"]:
                candidate = {"completion_rate": 0.95 if seed == 29 else 1.0, "gsm8k_accuracy": 0.8}
                plain = {"completion_rate": 1.0, "gsm8k_accuracy": 0.8}
                pairs.append(
                    {
                        **pair,
                        "numerator": {**pair["numerator"], "quality": candidate},
                        "denominator": {**pair["denominator"], "quality": plain},
                    }
                )
            sampled.append({**row, "pairs": pairs, "seed": seed, "sampler": "sample"})
    report = {"size": "70b", "rows": rows + sampled, "complete": True}
    result = comparison(report, gates, "think-off", "plain", "on", 32, SAMPLED, 1.1)
    assert result["verdict"] == "quality review required"
    assert len(result["sampled_quality"]) == 6


def test_duplicate_or_unscored_gate_is_rejected(tmp_path):
    record = dict(
        deployment_id="demo", arm="think-off", mode="off", block=1, partition=1, k=3, passed=False
    )
    path = tmp_path / "correctness.json"
    path.write_text(json.dumps({"gates": [record, record]}))
    with pytest.raises(ValueError, match="duplicate or unscored"):
        gate_index([path])
