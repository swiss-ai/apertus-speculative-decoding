#!/usr/bin/env bash
# Read the completed deployment and rank-zero log from the restricted campaign store.
python3.11 -B - "${deploy:?}" <<'PY'
import hashlib
import json
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
deployment = Path(sys.argv[1])
assert deployment.name == "808630"
first, last, ranks = 529, 6840, 32
paths = sorted(deployment.glob("consumed-rank*-pid*.jsonl"))
assert len(paths) == ranks
anchors = examples = supervised = input_tokens = 0
finish = {first: 0, last: 0}
digest = hashlib.sha256()
for rank, path in enumerate(paths):
    assert path.name.startswith(f"consumed-rank{rank:03d}-")
    with path.open("rb") as stream:
        for step, line in zip(range(first, last + 1), stream, strict=True):
            assert line.endswith(b"\n")
            row = json.loads(line)
            assert row["step"] == step and row["rank"] == rank
            n = row["counts"]
            assert n[1] == n[3] == row["off_anchors"] == 0
            assert 0 <= row["on_anchors"] <= min(512, n[2]) and n[2] <= n[4] <= 8192
            examples += n[0]
            supervised += n[2]
            input_tokens += n[4]
            anchors += row["on_anchors"]
            digest.update(line)
            if step in finish:
                finish[step] = max(finish[step], row["completed_unix_ns"])

log = deployment.parents[1] / "logs/train-808630-node0.log"
with log.open("rb") as stream:
    losses = [float(x) for line in stream for x in re.findall(rb"train/loss=([^,\s]+)", line)]
assert len(losses) == last - first + 1 and all(map(math.isfinite, losses))
result = {
    "job": deployment.name,
    "first_update": first,
    "last_update": last,
    "ranks": ranks,
    "unique_rank_updates": (last - first + 1) * ranks,
    "rank_ordered_jsonl_sha256": digest.hexdigest(),
    "on_examples": examples,
    "input_tokens": input_tokens,
    "on_supervised_tokens": supervised,
    "on_anchors": anchors,
    "off_examples": 0,
    "off_supervised_tokens": 0,
    "off_anchors": 0,
    "update_complete_utc": {
        step: datetime.fromtimestamp(t / 1e9, tz=UTC).isoformat(timespec="seconds")
        for step, t in finish.items()
    },
    "mean_seconds_between_updates": round((finish[last] - finish[first]) / 1e9 / (last - first), 4),
    "logged_training_losses": len(losses),
    "mean_first_100_logged_losses": round(mean(losses[:100]), 5),
    "mean_last_100_logged_losses": round(mean(losses[-100:]), 5),
}
print(json.dumps(result, indent=2))
PY
