#!/usr/bin/env bash
# Read the existing records in the restricted campaign store. No trainer or Slurm calls.
OPENBLAS_NUM_THREADS=1 python3 -B - "${root:?}" <<'PY'
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
root = Path(sys.argv[1])
run = root / "training/runs/opb70b-dec04-on-only"
packed = root / "matched/on-only/training-packs.npz"
report = root / "matched/comparison.json"
assert hashlib.sha256(report.read_bytes()).hexdigest() == (
    "a35f5bda41ba0435e5af4d51d4d067c7ab3d0228fe9ff438c6aaa3e8a8e746df"
)
data = json.loads(report.read_text())
steps, ranks = data["expected_optimizer_steps"], data["replicas"]
assert (steps, ranks) == (11257, 32)
digest = hashlib.sha256(packed.read_bytes()).hexdigest()
assert digest == "68ac3e7eca345140e5637f2276feef52a880da5ddff7184c9f45152588f614a2"
with np.load(packed, allow_pickle=False) as archive:
    counts, hashes = archive["counts"], archive["hashes"]
    assert int(archive["replicas"]) == ranks
assert counts.shape == (steps * ranks, 8) and hashes.shape == (steps * ranks,)
ranges = {"800867": (1, 528), "808630": (529, 6840), "814888": (6841, steps)}
seen = bytearray(steps * ranks)
anchors = 0
by_job = {}
replayed = bytearray(26 * ranks)
for job, (lo, hi) in ranges.items():
    verified = job_anchors = 0
    first = final = 0
    records_hash = hashlib.sha256()
    dep = run / "deployments" / job
    for path in sorted(dep.glob("consumed-rank*-pid*.jsonl")):
        with path.open("rb") as stream:
            for line in stream:
                assert line.endswith(b"\n")
                records_hash.update(line)
                row = json.loads(line)
                step, rank = row["step"], row["rank"]
                assert 0 <= rank < ranks and path.name.startswith(f"consumed-rank{rank:03d}-")
                assert 1 <= step <= steps
                slot = (step - 1) * ranks + rank
                assert row["fingerprint"].encode() == hashes[slot]
                assert row["counts"] == counts[slot].tolist()
                assert row["off_anchors"] == row["counts"][1] == row["counts"][3] == 0
                assert 0 <= row["on_anchors"] <= min(512, row["counts"][2])
                if job == "800867" and 529 <= step <= 554:
                    replayed[slot - 528 * ranks] += 1
                    continue
                assert lo <= step <= hi and not seen[slot]
                seen[slot] = 1
                verified += 1
                job_anchors += row["on_anchors"]
                if step == lo:
                    first = max(first, row["completed_unix_ns"])
                if step == hi:
                    final = max(final, row["completed_unix_ns"])
    assert verified == (hi - lo + 1) * ranks
    assert 0 < first < final
    by_job[job] = {
        "first_update": lo,
        "last_update": hi,
        "rank_updates": verified,
        "on_sampled_anchors": job_anchors,
        "all_receipt_files_sorted_by_name_sha256": records_hash.hexdigest(),
        "first_complete_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(first / 1e9)),
        "last_complete_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(final / 1e9)),
        "mean_seconds_between_updates": round((final - first) / 1e9 / (hi - lo), 4),
    }
    anchors += job_anchors
assert all(seen) and all(n == 2 for n in replayed)
with (run / "logs/train-814888-node0.log").open("rb") as stream:
    losses = [float(x) for line in stream for x in re.findall(rb"train/loss=([^,\s]+)", line)]
assert len(losses) == steps - 6840 and all(map(math.isfinite, losses))
by_job["814888"].update(
    logged_training_losses=len(losses),
    mean_first_100_logged_losses=round(mean(losses[:100]), 5),
    mean_last_100_logged_losses=round(mean(losses[-100:]), 5),
)
names = [
    "on_examples", "off_examples", "on_tokens", "off_tokens", "input_tokens",
    "inner_prefix_examples", "inner_suffix_examples", "terminal_eos_examples",
]
totals = {key: int(counts[:, k].sum()) for k, key in enumerate(names)}
assert all(data["arms"]["on-only"][k] == v for k, v in totals.items())
totals.update(
    verified_rank_updates=sum(seen),
    discarded_before_replay=sum(replayed),
    on_sampled_anchors=anchors,
    off_sampled_anchors=0,
    training_packs_sha256=digest,
    by_job=by_job,
)
print(json.dumps(totals, indent=2, sort_keys=True))
PY
