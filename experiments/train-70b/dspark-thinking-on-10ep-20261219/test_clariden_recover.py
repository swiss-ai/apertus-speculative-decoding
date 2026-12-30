"""Exercise preemption recovery without the model or cluster."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "methods/dspark/train/thinking-on"),
    str(ROOT / "methods/dspark/beverin"),
]

import clariden_recover as recover  # noqa: E402


def test_only_committed_receipts(tmp_path):
    src = tmp_path / "original"
    dst = tmp_path / "copy"
    rows = [json.dumps(dict(rank=4, step=i)) + "\n" for i in range(21525, 22047)]
    src.write_text("".join(rows))
    digest = recover.file_hash(src)
    recover.copy_log(src, dst, digest, 4)
    assert dst.read_text() == "".join(rows[:469])
    assert not dst.samefile(src) and recover.file_hash(src) == digest
    with pytest.raises(FileExistsError):
        recover.copy_log(src, dst, digest, 4)
    with pytest.raises(ValueError, match="changed"):
        recover.copy_log(src, tmp_path / "stale", "0" * 64, 4)
    for i, bad in enumerate((rows[:-1], rows + [rows[-1]], [rows[1], *rows[1:]], rows[::-1])):
        src.write_text("".join(bad))
        with pytest.raises(ValueError):
            recover.copy_log(src, tmp_path / f"out{i}", recover.file_hash(src), 4)


def test_live_manifests():
    run = "training/runs/opb70b-on-10ep-dec22/"
    base = "clariden-trial-21460-783798d12032a40bfc1a10a9e09fd02871b520a6/"
    for job, prefix in [(recover.PARENT, run), (recover.PREEMPTED, base + run)]:
        assert len(recover.cuda_logs(job, prefix, 32)) == 32
        with pytest.raises(ValueError, match="incomplete"):
            recover.cuda_logs(job, "another-run/", 32)
    assert recover.file_hash(recover.PROOF / "manifest.sha256") == recover.FINISH_SHA


def test_wrong_history():
    prev = recover.read(recover.BASE / "segment-receipts.json")
    span = recover.read(recover.PROOF / "retained-through-21993.json")
    kept = dict(prev, verified_rank_updates=703776)
    for k in ("sampled_anchors", "on_examples", "on_tokens"):
        kept[k] += span[k]
    kept["on_sampled_anchors"] = kept["sampled_anchors"]
    recover.verify_counts(kept, 21993, span, prev)
    for k in (
        "replayed_rank_updates",
        "off_examples",
        "on_examples",
        "on_tokens",
        "sampled_anchors",
        "verified_rank_updates",
    ):
        with pytest.raises(ValueError):
            recover.verify_counts({**kept, k: kept[k] + 1}, 21993, span, prev)
    with pytest.raises(ValueError):
        recover.verify_counts(kept, 22046, span, prev)


def test_preempted_optimizer_size(tmp_path):
    live = tmp_path / "0"
    live.mkdir()
    marker = recover.read(recover.PROOF / "verified-finite.json")
    for name in recover.CHECKPOINT_FILES:
        payload = (
            recover.read(recover.PROOF / "final-training-state.json")
            if name == "training_state.json"
            else {}
        )
        (live / name).write_text(json.dumps(payload))
        marker["files"][name] = (live / name).stat().st_size
    recover.save(live / "verified-finite.json", marker)
    plan = recover.pinned_schedule()
    recover.active_marker(live.parent, recover.PREEMPTED, recover.SAVED, plan)
    (live / "optimizer_state_dict.pt").write_bytes(b"wrong optimizer size")
    with pytest.raises(ValueError, match="optimizer_state_dict"):
        recover.active_marker(live.parent, recover.PREEMPTED, recover.SAVED, plan)
