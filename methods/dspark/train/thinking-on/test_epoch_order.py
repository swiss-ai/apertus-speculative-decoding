import hashlib
import json

import numpy as np
import pytest
from epoch_order import learning_rate, pack_ids, pinned_schedule
from export_training import audit_consumption
from regenerate import digest


def test_frozen_production_permutations_and_lr():
    schedule = pinned_schedule()
    matrix = pack_ids(schedule, 32, 360224)
    assert matrix.shape == (112570, 32)
    assert matrix[9303, 27] == 17729
    assert learning_rate(schedule, 640) == pytest.approx(0.0003 * 640 / 1125)
    assert learning_rate(schedule, 1125) == 0.0003
    for epoch in schedule["epochs"]:
        end = epoch["last_update"]
        pairs = matrix[epoch["first_update"] - 1 : end]
        assert np.array_equal(np.sort(pairs, axis=None), np.arange(360224))
        assert learning_rate(schedule, end) == epoch["lr_after_last_update"]
    with pytest.raises(ValueError, match="ranks"):
        pack_ids(schedule, 16, 360224)
    with pytest.raises(ValueError, match="horizon"):
        pack_ids({**schedule, "total_updates": 640}, 32, 360224)
    with pytest.raises(ValueError, match="permutation"):
        pack_ids({**schedule, "sampler_seed": 1}, 32, 360224)


def test_audit_repeats_packs_but_counts_unique_global_updates(tmp_path):
    deploy = tmp_path / "deploy"
    job = deploy / "101"
    job.mkdir(parents=True)
    archive = tmp_path / "packs.npz"
    counts = [[1, 0, n, 0, n + 1, 1, 1, 1] for n in range(10, 14)]
    hashes = [str(i) * 64 for i in range(4)]
    np.savez(archive, counts=counts, hashes=np.array(hashes, dtype="S64"), replicas=2)
    plan = {
        "ranks": 2,
        "sampler_seed": 0,
        "updates_per_epoch": 2,
        "total_updates": 4,
        "training_packs_sha256": digest(archive),
        "epochs": [
            {
                "epoch": e + 1,
                "pack_order_sha256": hashlib.sha256(
                    np.random.default_rng(e).permutation(4).astype("<u4")
                ).hexdigest(),
            }
            for e in range(2)
        ],
    }
    matrix = pack_ids(plan, 2, 4)
    logs = [job / f"consumed-rank{rank:03d}-pid101.jsonl" for rank in range(2)]
    for rank, log in enumerate(logs):
        for s, pack in enumerate(matrix[:3, rank]):
            item = {
                "step": s + 1,
                "rank": rank,
                "epoch": s // 2,
                "pack_id": int(pack),
                "fingerprint": hashes[pack],
                "counts": counts[pack],
                "on_anchors": 3,
                "off_anchors": 0,
                "completed_unix_ns": s + 1,
            }
            with log.open("a") as stream:
                print(json.dumps(item), file=stream)

    def audit(steps=3):
        return audit_consumption(deploy, archive, steps, plan)

    assert audit()["on_tokens"] == sum(counts[p][2] for p in matrix[:3].flat)
    assert audit()["verified_rank_updates"] == 6
    with pytest.raises(ValueError, match="incomplete"):
        audit(4)
    original = logs[1].read_text()
    logs[1].write_text(original + json.dumps(item) + "\n")
    assert audit()["replayed_rank_updates"] == 1
    for override in (
        {"pack_id": 99},
        {"rank": 0},
        {"epoch": 0},
        {"on_anchors": 4},
        {"fingerprint": "incorrect"},
        {"counts": counts[0][1:]},
    ):
        logs[1].write_text(original + json.dumps({**item, **override}) + "\n")
        with pytest.raises(ValueError):
            audit()
    archive.write_bytes(archive.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed"):
        audit()
