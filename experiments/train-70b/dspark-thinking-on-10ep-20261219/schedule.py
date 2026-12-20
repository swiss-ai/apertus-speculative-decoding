"""Calculate the proposed ten-epoch schedule locally from archived campaign records."""

import hashlib
import json
from pathlib import Path

import numpy as np

ASSEMBLY_SHA256 = "a35f5bda41ba0435e5af4d51d4d067c7ab3d0228fe9ff438c6aaa3e8a8e746df"
PACKS_SHA256 = "68ac3e7eca345140e5637f2276feef52a880da5ddff7184c9f45152588f614a2"
EPOCHS = 10
PEAK_LR = 0.0003


def learning_rate(completed, total):
    """Rate after this many updates, used by the next update."""
    if not 0 <= completed <= total or total < 100:
        raise ValueError("invalid scheduler position or horizon")
    warmup = total // 100
    if completed < warmup:
        return PEAK_LR * (completed / warmup)
    return PEAK_LR * ((total - completed) / (total - warmup))


def pack_order(seed, epoch, steps, ranks):
    """Return base-pack IDs indexed by zero-based local update and trainer rank."""
    rng = np.random.Generator(np.random.PCG64(seed + epoch))
    ids = rng.permutation(steps * ranks).astype("<u4")
    return ids.reshape(steps, ranks)


def build():
    recovery = (
        Path(__file__).resolve().parents[3] / "results/70b/dspark/thinking-data-20261204/recovery"
    )
    raw = (recovery / "4148251-comparison.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ASSEMBLY_SHA256:
        raise ValueError("unexpected assembly record")
    data = json.loads(raw)
    arm = data["arms"]["on-only"]
    steps = data["expected_optimizer_steps"]
    ranks = data["replicas"]
    total = EPOCHS * steps
    epochs = []
    for epoch in range(EPOCHS):
        order = pack_order(data["sampler_seed"], epoch, steps, ranks)
        if not np.array_equal(np.sort(order, axis=None), np.arange(steps * ranks)):
            raise ValueError("missing or repeated pack")
        end = (epoch + 1) * steps
        epochs.append(
            {
                "epoch": epoch + 1,
                "first_update": end - steps + 1,
                "last_update": end,
                "lr_after_last_update": learning_rate(end, total),
                "pack_order_sha256": hashlib.sha256(order.tobytes()).hexdigest(),
            }
        )
    if len({e["pack_order_sha256"] for e in epochs}) != EPOCHS:
        raise ValueError("a pack order was reused")
    return {
        "status": "plan",
        "initialization": "fresh",
        "arm": "on-only",
        "target_revision": data["model_revision"],
        "dataset_manifest_sha256": arm["dataset_manifest_sha256"],
        "training_packs_sha256": PACKS_SHA256,
        "heldout_split_sha256": data["heldout_split_sha256"],
        "optimizer_seed": data["optimizer_seed"],
        "sampler_seed": data["sampler_seed"],
        "ranks": ranks,
        "updates_per_epoch": steps,
        "total_updates": total,
        "warmup_updates": total // 100,
        "peak_lr": PEAK_LR,
        "scheduler": "linear",
        "total_rank_updates": ranks * total,
        "total_example_presentations": arm["on_examples"] * EPOCHS,
        "total_supervised_token_presentations": arm["on_tokens"] * EPOCHS,
        "validation_rows_per_epoch": data["validation_rows"],
        "epochs": epochs,
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
