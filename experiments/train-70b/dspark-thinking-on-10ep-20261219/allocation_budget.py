"""Project one possible allocation sequence. Uses only the local schedule, no scheduler calls."""

import csv
import json
import sys
from math import ceil, floor, isfinite
from pathlib import Path

PILOT = 640
STARTUP = 60 * 60
SHUTDOWN = 40 * 60
USABLE = 24 * 3600 - STARTUP - SHUTDOWN


def project(schedule, update_seconds=13, validation_seconds=7 * 3600 + 30 * 60):
    """Reserve each validation in full, leaving the last training step with that pass."""
    steps = schedule["updates_per_epoch"]
    total = schedule["total_updates"]
    if (schedule["initialization"], schedule["arm"], steps, total) != (
        "fresh",
        "on-only",
        11257,
        112570,
    ):
        raise ValueError("expected the fresh ten-epoch thinking-on schedule")
    # The trainer saves every round(steps / 128) updates, omitting saves
    # closer than a quarter of that interval to the end of the epoch.
    interval = round(steps / 128)
    last_save = (steps - ceil(interval / 4)) // interval * interval
    if not all(isfinite(t) and t > 0 for t in (update_seconds, validation_seconds)):
        raise ValueError("expected positive finite timings")
    if update_seconds * steps <= USABLE:
        raise ValueError("this projection assumes less than one full training epoch per job")
    if (steps - last_save + 1) * update_seconds + validation_seconds > USABLE:
        raise ValueError("the final block and its validation need a larger time budget")
    done = 0
    jobs = []
    while done < total:
        boundary = (done // steps + 1) * steps
        required = boundary - done + int(boundary < total)
        validate = None
        if not jobs:
            end = PILOT
        elif required * update_seconds + validation_seconds <= USABLE:
            # At a non-final boundary the next step must also fit. Stopping on
            # the last update would trigger a mid-epoch save before validation.
            validate = boundary // steps
            end = min(total, done + floor((USABLE - validation_seconds) / update_seconds))
        else:
            end = min(boundary - steps + last_save, done + floor(USABLE / update_seconds))
        used = STARTUP + SHUTDOWN + (end - done) * update_seconds
        if validate:
            used += validation_seconds
        limit = (24 if jobs else 6) * 3600
        if used > limit or end <= done or (end < total and end % steps == 0):
            raise ValueError("invalid allocation boundary")
        jobs.append((len(jobs) + 1, done + 1, end, end - done, validate, ceil(used / 60)))
        done = end
    if [row[4] for row in jobs if row[4]] != list(range(1, 11)):
        raise ValueError("validation omitted or duplicated")
    return jobs


if __name__ == "__main__":
    from schedule import PEAK_LR, learning_rate

    plan = json.loads(Path(__file__).with_name("schedule.json").read_text())
    if (
        plan["scheduler"] != "linear"
        or plan["peak_lr"] != PEAK_LR
        or plan["warmup_updates"] != plan["total_updates"] // 100
    ):
        raise ValueError("unexpected learning-rate schedule")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        (
            "allocation",
            "first_update",
            "last_update",
            "updates",
            "validate_epoch",
            "budget_minutes",
            "prior_global_step",
            "start_epoch_index",
            "skip_local_updates",
            "first_update_lr",
        )
    )
    for job in project(plan):
        completed = job[1] - 1
        epoch, skip = divmod(completed, plan["updates_per_epoch"])
        rate = learning_rate(completed, plan["total_updates"])
        writer.writerow((*job, completed, epoch, skip, rate))
