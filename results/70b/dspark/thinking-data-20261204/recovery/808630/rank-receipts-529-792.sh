#!/usr/bin/env bash
# Read existing rank records in the campaign store. Set deploy and proof to the
# deployment and recovery directories named in the accompanying README.
python3.11 -B - "${deploy:?}" "${proof:?}" <<'PY'
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
d, proof = map(Path, sys.argv[1:])
assert d.name == "808630"
expected = json.loads((proof / "check-808627/preflight.json").read_text())["on-only"]["pack_sha256"]
data = {}
for p in d.glob("consumed-rank*-pid*.jsonl"):
    with p.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            entry = json.loads(line)
            s = entry["step"]
            r = entry["rank"]
            if s > 792:
                break
            assert p.name.startswith(f"consumed-rank{r:03d}-")
            assert (s, r) not in data and 0 <= r < 32 and 529 <= s <= 792
            assert entry["off_anchors"] == entry["counts"][1] == entry["counts"][3] == 0
            assert 0 <= entry["on_anchors"] <= 512
            assert len(entry["fingerprint"]) == 64
            data[(s, r)] = entry
assert len(data) == 32 * (792 - 528)
assert data[555, 1]["fingerprint"] == expected
assert data[555, 1]["counts"][4] == 8192


def iso(t):
    return (
        datetime.fromtimestamp(t / 1e9, tz=UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    )


def digest(lst):
    return hashlib.sha256(json.dumps(lst, separators=(",", ":")).encode()).hexdigest()


def key(i):
    x = data[i]
    return i, (x["fingerprint"], x["counts"])


assert (
    digest([key(i) for i in sorted(data) if i[0] <= 555])
    == "b35857b69f66dd83fedcc73fccb8172c6d26753a79c4b015f73335254865db96"
)
out = {
    "job": "808630",
    "first_update": 529,
    "last_update": 792,
    "ranks": 32,
    "unique_rank_updates": len(data),
    "on_anchors": sum(e["on_anchors"] for e in data.values()),
    "off_anchors": sum(e["off_anchors"] for e in data.values()),
    "sorted_step_rank_fingerprints_and_counts_sha256": digest([key(i) for i in sorted(data)]),
    "update_complete_utc": {
        s: iso(max(data[s, r]["completed_unix_ns"] for r in range(32)))
        for s in [529, 554, 555, 556, 616, 704, 792]
    },
}
print(json.dumps(out, indent=2))
PY
