"""Publish full-corpus matching with an aggregate hardware-cohort table for both arms."""

import argparse
import bisect
import collections
import csv
import json
import tempfile
from pathlib import Path

from index_off import row_key
from match_training import run


def strata(allocation, coverage):
    ends = [int(item["last_id"][4:]) for item in coverage["parts"]]
    out = collections.defaultdict(collections.Counter)
    with allocation.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["on_id"] != row["mix_id"]:
                raise ValueError("different source IDs in hardware strata table")
            conv, _ = row_key(row["on_id"])
            part = coverage["parts"][bisect.bisect_left(ends, conv)]
            if conv < int(part["first_id"][4:]):
                raise ValueError("source conversation outside verified cohort")
            for arm, prefix in (("on-only", "on"), ("mixed", "mix")):
                key = "/".join((row["split"], arm, part["teacher_cluster"], row[prefix + "_mode"]))
                out[key]["examples"] += 1
                out[key]["input_tokens"] += int(row[prefix + "_input"])
                out[key]["supervised_tokens"] += int(row[prefix + "_input"]) - int(
                    row[prefix + "_prompt"]
                )
    return dict(out)


def assemble(args):
    dest = args.out
    if dest.exists():
        raise FileExistsError(str(dest))
    with tempfile.TemporaryDirectory(dir=str(dest.parent)) as tmp:
        args.out = Path(tmp) / "matched"
        run(args)
        report = args.out / "comparison.json"
        data = json.loads(report.read_text())
        coverage = json.loads((args.campaign / "coverage.json").read_text())
        table = strata(args.out / "allocation.tsv", coverage)
        for arm in ("on-only", "mixed"):
            rows = [r for k, r in table.items() if k.startswith("train/" + arm + "/")]
            budget = data["arms"][arm]
            if (
                sum(v["examples"] for v in rows) != data["train_rows"]
                or sum(v["supervised_tokens"] for v in rows)
                != budget["on_tokens"] + budget["off_tokens"]
            ):
                raise ValueError("source hardware strata disagree with the packed training budget")
        data["paired_thinking_on_generation_cohort_by_split_arm_and_row_mode"] = table
        report.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
        args.out.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "out", "cache"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--replicas", type=int, default=32)
    assemble(p.parse_args())
