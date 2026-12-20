#!/usr/bin/env bash
# Read existing metadata only. Use root=<restricted campaign directory>.
python3.11 -B - "${root:?}" <<'PY'
import hashlib
import json
import re
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
root = Path(sys.argv[1])
campaign = root / "training"
run = campaign / "runs/opb70b-dec04-on-only"
logs = run / "logs"
batch = campaign / "logs/dspark-70b-opb70b-dec04-on-only-814888.out"
split = json.loads((root / "matched/comparison.json").read_text())
assert split["validation_rows"] == 274948
# Complete-line byte offsets saved during the last poll before the 16:22:15 UTC alarm.
ends = [
    4897100,
    4887200,
    4885485,
    4902693,
    4893954,
    4890778,
    4890029,
    4888928,
    4876664,
    4903234,
    4881440,
    4889158,
    4873142,
    4894954,
    4892851,
    4897402,
]
start = b"12:21:21"
records = []
for node, end in enumerate(ends):
    path = logs / f"extract-814888-node{node}.log"
    with path.open("rb") as stream:
        stream.seek(end - 2_000_000)
        blob = stream.read(2_000_000)
    assert len(blob) == 2_000_000 and blob.endswith(b"\n")
    markers = list(re.finditer(rb"INFO 12-20 (\d\d:\d\d:\d\d) .*?Avg prompt throughput:", blob))
    assert markers[0][1] < start
    first = next(m for m in markers if m[1] >= start)
    window = next(m for m in markers if m[1] >= b"16:11:30")
    last = next(m for m in markers if m[1] >= b"16:21:30")
    data = blob[first.start() :]
    req = rb'"POST /v1/completions HTTP/1.1" ([0-9]{3})'
    codes = re.findall(req, data)
    recent = re.findall(req, blob[window.start() : last.start()])
    assert codes and recent and all(code == b"200" for code in codes)
    records.append(
        {
            "node": node,
            "through_byte_exclusive": end,
            "first_sample_utc": first[1].decode(),
            "http_200": len(codes),
            "window_start_utc": window[1].decode(),
            "window_end_utc": last[1].decode(),
            "window_http_200": len(recent),
            "slice_sha256": hashlib.sha256(data).hexdigest(),
        }
    )

with (logs / "train-814888-node0.log").open("rb") as stream:
    stream.seek(-65536, 2)
    trainer = stream.read()
assert b"[12:21:21] INFO     Validation epoch 1/1 started" in trainer
assert b"Validation epoch 1/1 completed" not in trainer
assert b"16:23:16." in trainer and b"closing signal SIGTERM" in trainer
assert b"got signal: 15" in trainer
# Freeze the batch log through the last node's second launch.
with batch.open("rb") as stream:
    prefix = stream.read(19106)
assert hashlib.sha256(prefix).hexdigest() == (
    "a6722d23b1d6fa98411a019c5175d368fb1debd5c6a24e29061614511d86e0ec"
)
events = prefix.decode("utf-8")
alarm = re.findall(
    r"\[(\S+)\] (\S+) STALL: no event since 'Validation epoch 1/1 started' for 240 min",
    events,
)
starts = re.findall(r"\[(\S+)\] (\S+) torchrun start \(attempt 2\)", events)
assert len(alarm) == len(starts) == 16
assert len({n for _, n in alarm}) == 16
assert {n for _, n in alarm} == {n for _, n in starts}
assert events.count("torchrun rc=1 (attempt 1)") == 16
assert events.count("ROLLBACK: hidden-state cache cleared") == 16
archive = run / "checkpoints/epochs/epoch-0"
state = json.loads((archive / "training_state.json").read_text())
assert state == {"epoch": 0, "global_step": 11257, "local_step": 0}
marker = json.loads((archive / "verified-finite.json").read_text())
assert marker["finite"] and marker["job_id"] == "814888" and marker["global_step"] == 11257
with (logs / "train-814888.a2-node0.log").open("rb") as stream:
    retry = stream.read(65536)
resume = re.search(rb"BEVERIN_MULTI_EPOCH_RESUME (\{[^\n]+\})", retry)
assert resume and json.loads(resume[1])["saved"] == state
assert b"[16:28:08] INFO     BEVERIN_VALIDATION_ONLY: resuming final" in retry
assert b"validation at step 11257" in retry
assert b'BEVERIN_PENDING_VALIDATION {"epoch": 0}' in retry
assert b"Validation epoch 1/1 started" in retry
result = {
    "job": "814888",
    "attempt": 1,
    "archived_state": state,
    "validation_complete": False,
    "validation_started_utc": "2026-12-20T12:21:21Z",
    "observed_utc": "2026-12-20T16:22:06Z",
    "validation_rows": split["validation_rows"],
    "observed_completion_http_200": sum(row["http_200"] for row in records),
    "observed_completion_non_200": 0,
    "recent_http_200": sum(row["window_http_200"] for row in records),
    "watchdog_alarms": len(alarm),
    "first_alarm_utc": min(t for t, _ in alarm),
    "last_alarm_utc": max(t for t, _ in alarm),
    "rank_zero_node_sigterm_utc": "2026-12-20T16:23:16Z",
    "automatic_retry_first_start_utc": min(t for t, _ in starts),
    "automatic_retry_last_start_utc": max(t for t, _ in starts),
    "retry_validation_utc": "2026-12-20T16:28:08Z",
    "retry_saved_state": json.loads(resume[1])["saved"],
    "nodes": records,
}
print(json.dumps(result, indent=2))
PY
