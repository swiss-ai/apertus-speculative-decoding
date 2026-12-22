"""Resolve each (global update, rank) to a whole pack from the frozen assembly."""

import hashlib
import json
import math
from pathlib import Path

SCHEDULE = (
    Path(__file__).resolve().parents[4]
    / "experiments/train-70b/dspark-thinking-on-10ep-20261219/schedule.json"
)
SCHEDULE_SHA256 = "05923c0044741c44d03e22f934686aca2ec378a5877e4cbd9067c602356be584"


def pinned_schedule():
    raw = SCHEDULE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SCHEDULE_SHA256:
        raise ValueError("unexpected ten-epoch schedule")
    return json.loads(raw)


def pack_ids(schedule, world, count):
    """Rows are chronological. Resume always indexes them with the original global step."""
    import numpy as np

    steps = schedule["updates_per_epoch"]
    epochs = schedule["epochs"]
    if (
        world != schedule["ranks"]
        or count != steps * world
        or len(epochs) * steps != schedule["total_updates"]
    ):
        raise ValueError("frozen pack count, ranks or scheduler horizon changed")
    orders = np.empty((len(epochs) * steps, world), dtype="<u4")
    for index, entry in enumerate(epochs):
        rng = np.random.Generator(np.random.PCG64(schedule["sampler_seed"] + index))
        matrix = orders[index * steps : (index + 1) * steps]
        matrix[:] = rng.permutation(count).reshape(steps, world)
        if (
            entry["epoch"] != index + 1
            or hashlib.sha256(matrix.tobytes()).hexdigest() != entry["pack_order_sha256"]
        ):
            raise ValueError(f"pack permutation mismatch at epoch {index + 1}")
    return orders


def learning_rate(schedule, step):
    warmup, total = schedule["warmup_updates"], schedule["total_updates"]
    if not 0 <= step <= total:
        raise ValueError("step outside the schedule")
    fraction = step / warmup if step < warmup else (total - step) / (total - warmup)
    return schedule["peak_lr"] * fraction


def check_optimizer(trainer, schedule):
    """Check the restored horizon and both learning rates before consuming the next pack."""
    from speculators.train.trainer import _resolve_scheduler_steps

    cfg = trainer.config
    steps = schedule["updates_per_epoch"]
    position = trainer.global_step
    if (
        cfg.num_epochs != len(schedule["epochs"])
        or cfg.max_steps is not None
        or cfg.optimizer != "muon"
        or cfg.lr != schedule["peak_lr"]
        or cfg.muon_lr != cfg.lr
        or cfg.scheduler_type != "linear"
        or len(trainer.train_loader) != steps
        or trainer.val_loader is None
        or _resolve_scheduler_steps(cfg, steps)
        != (schedule["warmup_updates"], schedule["total_updates"])
        or divmod(position, steps) != (trainer.current_epoch, trainer._resume_local_step)
        or len(trainer.schedulers) != 2
        or len(trainer.optimizers) != 2
    ):
        raise ValueError("trainer does not match the full epoch schedule")
    expected = learning_rate(schedule, position)
    for optimizer, scheduler in zip(trainer.optimizers, trainer.schedulers, strict=True):
        if (
            scheduler.last_epoch != position
            or (position and not optimizer.state)
            or any(
                not math.isclose(rate, expected, rel_tol=1e-10)
                for rate in [*scheduler.get_last_lr(), *(g["lr"] for g in optimizer.param_groups)]
            )
        ):
            raise ValueError("optimizer or scheduler was not restored at the expected step")
    if trainer.rank == 0:
        print(
            f"DSPARK_SCHEDULE epochs={cfg.num_epochs} per_epoch={steps} "
            f"total={schedule['total_updates']} warmup={schedule['warmup_updates']} "
            f"step={position} next_lr={expected}",
            flush=True,
        )
