"""Reduce two paired 70B blocks at the off-trained reference's frozen depths."""

import argparse
import runpy
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import geometric_mean

from apertus_bench.dspark_paired import (
    BLOCKS,
    MATCHED_HEADS,
    SLICES,
    read_json,
    selection_key,
    stage_cells,
    write_json,
)
from apertus_bench.dspark_paired_report import collect, pair
from apertus_bench.workloads import file_sha256


def load_gates(root):
    gates = {}
    for path in root.glob("block-*/partition-*/correctness.json"):
        allocation = read_json(path.with_name("allocation-status.json"))
        if not allocation["timing_valid"] or not allocation["runtime_passed"]:
            raise ValueError(f"invalid runtime or timings in {path.parent}")
        for row in read_json(path)["gates"]:
            key = (row["deployment_id"], row["mode"])
            if key in gates:
                raise ValueError(f"repeated gate {key}")
            gates[key] = row
    return gates


def summarize(campaign: Path, selection_file: Path):
    root = campaign / "matched"
    selection = read_json(selection_file)
    pins_file = campaign / "candidate-heads.json"
    pins = read_json(pins_file)
    digests = {arm: entry["checkpoint_sha256"] for arm, entry in pins.items()}
    runtime = Path(__file__).resolve().parents[1] / "dspark-kgrid/run-block.py"
    digests["think-off"] = runpy.run_path(str(runtime))["DRAFTER_CHECKPOINT_SHA256"]
    pins_sha = file_sha256(pins_file)
    selection_sha = file_sha256(selection_file)
    _, records = collect(root, "matched", "70b")
    expected_records = BLOCKS["matched"] * 4 * len(stage_cells("matched", 1))
    if len(records) != expected_records:
        raise ValueError(f"expected {expected_records} cells, found {len(records)}")
    gates = load_gates(root)
    rows = []
    groups = defaultdict(list)
    for block in range(1, BLOCKS["matched"] + 1):
        for cell in stage_cells("matched", block):
            k = selection["selected"][selection_key("think-off", cell.mode, cell.concurrency)]
            plain = records[block, "plain", 0, cell.id]
            arms = {"plain": plain}
            passed = {"plain": True}
            for arm in MATCHED_HEADS:
                record = records[block, arm, k, cell.id]
                arms[arm] = record
                if record.extra["checkpoint_sha256"] != digests[arm]:
                    raise ValueError(f"wrong {arm} checkpoint in {record.path}")
                gate = gates[record.extra["deployment_id"], cell.mode]
                if (gate["arm"], gate["k"], gate["plain_deployment_id"]) != (
                    arm,
                    k,
                    plain.extra["deployment_id"],
                ):
                    raise ValueError(f"gate belongs to another pairing in {record.path}")
                passed[arm] = gate["passed"]
            for record in arms.values():
                if (
                    record.extra["candidate_heads_sha256"] != pins_sha
                    or record.metadata["selection_sha256"] != selection_sha
                    or record.metadata["corpus_sha256"] != selection["corpus_sha256"]
                ):
                    raise ValueError(f"unmatched campaign inputs in {record.path}")
            for denominator, numerator in combinations(arms, 2):
                result = pair(arms[numerator], arms[denominator], cell)
                result.update(
                    cell=cell.to_dict(), gates_passed=passed[numerator] and passed[denominator]
                )
                rows.append(result)
                groups[numerator, denominator, cell.mode, cell.concurrency].append(result)
    summary = []
    for (num, den, mode, load), matches in groups.items():
        blocks = []
        for block in range(1, BLOCKS["matched"] + 1):
            block_rows = [item for item in matches if item["block"] == block]
            if {r["cell"]["slice"] for r in block_rows} != set(SLICES):
                raise ValueError("missing a matched workload slice")
            blocks.append(geometric_mean(r["speedup"] for r in block_rows))
        for name in SLICES:
            jobs = [r["slurm_job_id"] for r in matches if r["cell"]["slice"] == name]
            if len(set(jobs)) != BLOCKS["matched"]:
                raise ValueError(f"repeated allocation in {name}")
        summary.append(
            {
                "numerator": num,
                "denominator": den,
                "mode": mode,
                "concurrency": load,
                "block_speedups": blocks,
                "geomean_speedup": geometric_mean(blocks),
                "all_correctness_gates_passed": all(r["gates_passed"] for r in matches),
            }
        )
    for arm, record in pins.items():
        receipt = campaign / "training" / arm / "training-receipt.json"
        if file_sha256(receipt) != record["training_receipt_sha256"]:
            raise ValueError(f"archived {arm} training receipt differs from frozen export")
    return {
        "training": {arm: record["training"] for arm, record in pins.items()},
        "supervised_token_delta_mixed_minus_on_only": (
            pins["mixed"]["training"]["supervised_tokens"]
            - pins["on-only"]["training"]["supervised_tokens"]
        ),
        "selection_sha256": selection_sha,
        "candidate_heads_sha256": pins_sha,
        "checkpoints": digests,
        "summary": summary,
        "pairs": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.campaign, args.selection))
