"""Tie each thinking-on evaluation to one verified end-of-epoch model."""

import json
import math
import os

from epoch_order import SCHEDULE_SHA256, learning_rate, pinned_schedule
from pilot_gate import file_hash
from single_epoch import atomic_json, valid_metrics

CHECKPOINT_FILES = (
    "config.json",
    "training_state.json",
    "model.safetensors",
    "optimizer_state_dict.pt",
    "scheduler_state_dict.pt",
)

METRICS = {
    "loss_epoch",
    "tv_loss_epoch",
    "ce_loss_epoch",
    "accept_rate_epoch",
    "accept_len_epoch",
    "full_acc_epoch",
    "eal_epoch",
    "confidence_loss_epoch",
    "confidence_abs_error_epoch",
    "confidence_pred_mean_epoch",
    "confidence_cumprod_bias_epoch",
    *(f"position_{i}_acc_epoch" for i in range(8)),
}


def read(path):
    return json.loads(path.read_text())


def check_state(folder, step, plan):
    state = read(folder / "training_state.json")
    marker = read(folder / "verified-finite.json")
    steps = plan["updates_per_epoch"]
    expected = {"epoch": (step - 1) // steps, "local_step": step % steps, "global_step": step}
    if (
        not 0 < step <= plan["total_updates"]
        or state != expected
        or any(marker.get(k) != v for k, v in expected.items())
        or marker["world_size"] != plan["ranks"]
        or marker["finite"] is not True
        or len(marker["learning_rates"]) != 2
        or any(
            not math.isclose(v, learning_rate(plan, step), rel_tol=1e-10)
            for v in marker["learning_rates"]
        )
    ):
        raise ValueError(f"checkpoint state or learning rates differ at update {step}")
    for name in ("config.json", "training_state.json", "model.safetensors"):
        if not (folder / name).stat().st_size == marker["files"][name] > 0:
            raise ValueError(f"invalid archive file {name}")
    return marker


def evidence(folder, epoch, plan):
    step = (epoch + 1) * plan["updates_per_epoch"]
    check_state(folder, step, plan)
    metrics = read(folder / "val_metrics.json")
    if not valid_metrics(metrics) or not METRICS.issubset(metrics):
        raise ValueError("missing or nonfinite held-out metric")
    return {
        "epoch": epoch,
        "global_step": step,
        "schedule_sha256": SCHEDULE_SHA256,
        "sha256": {
            name: file_hash(folder / name)
            for name in (
                "training_state.json",
                "config.json",
                "verified-finite.json",
                "val_metrics.json",
            )
        },
    }


def record_validation(folder, epoch):
    output = folder / "validation.json"
    if output.exists():
        raise ValueError(f"duplicate validation for epoch {epoch + 1}")
    model = folder / "model.safetensors"
    if not model.samefile(folder.parents[1] / "0/model.safetensors"):
        raise ValueError("archived and validated checkpoints differ")
    item = evidence(folder, epoch, pinned_schedule())
    item.update(job_id=os.environ["SLURM_JOB_ID"], model_sha256=file_hash(model))
    atomic_json(output, item)


def checked_validation(folder, epoch, plan, *, check_weights):
    item = read(folder / "validation.json")
    expected = evidence(folder, epoch, plan)
    if (
        any(item.get(key) != value for key, value in expected.items())
        or not str(item["job_id"]).isdigit()
        or len(item["model_sha256"]) != 64
        or (check_weights and item["model_sha256"] != file_hash(folder / "model.safetensors"))
    ):
        raise ValueError("stale epoch validation evidence")
    return item


def completion(root, plan):
    records = []
    for index in range(len(plan["epochs"])):
        folder = root / "epochs" / f"epoch-{index}"
        item = checked_validation(folder, index, plan, check_weights=True)
        records.append(item)
    if len({item["sha256"]["val_metrics.json"] for item in records}) != len(records):
        raise ValueError("duplicated held-out results")
    if len({item["model_sha256"] for item in records}) != len(records):
        raise ValueError("duplicated epoch weights")
    live = root / "0"
    check_state(live, plan["total_updates"], plan)
    if not all(
        (folder / name).samefile(live / name)
        for name in (
            "training_state.json",
            "config.json",
            "verified-finite.json",
            "model.safetensors",
        )
    ):
        raise ValueError("last validated archive differs from the final checkpoint")
    return {
        "global_step": plan["total_updates"],
        "epochs": records,
        "validation": read(folder / "val_metrics.json"),
    }


def final_snapshot(root, plan):
    """Stream all five file hashes on the allocated batch node before a validation retry."""
    live = root / "0"
    marker = check_state(live, plan["total_updates"], plan)
    if not all((live / n).stat().st_size == marker["files"][n] > 0 for n in CHECKPOINT_FILES):
        raise ValueError("incomplete final checkpoint")
    return {
        "checkpoint": str(live),
        "finite": True,
        "verified_finite_marker": marker,
        "sha256": {n: file_hash(live / n) for n in CHECKPOINT_FILES},
    }


def start_final_validation(root, deployment, plan):
    last = len(plan["epochs"]) - 1
    if (root / "epochs" / f"epoch-{last}" / "validation.json").exists():
        raise ValueError("the last epoch already has a validation record")
    atomic_json(deployment / "before-validation.json", final_snapshot(root, plan))


def finish_final_validation(root, deployment, plan, initial, content):
    """Only a new held-out pass of the last saved model can finish with zero updates."""
    before = read(deployment / "before-validation.json")
    scan = read(deployment / "finiteness-scan.json")
    current = final_snapshot(root, plan)
    if (
        scan.get("scan_job_id") != deployment.name
        or before != current
        or any(scan.get(k) != v for k, v in current.items())
    ):
        raise ValueError("validation changed the model or lacks its independent scan")
    if any(deployment.glob("consumed-rank*-pid*.jsonl")):
        raise ValueError("unexpected training receipts during final validation")
    result = completion(root, plan)
    if result["epochs"][-1]["job_id"] != deployment.name:
        raise ValueError("the final validation belongs to a different allocation")

    def events(label):
        return [json.loads(s[len(label) :]) for s in content.splitlines() if s.startswith(label)]

    count = len(plan["epochs"])
    if (
        events("BEVERIN_MULTI_EPOCH_RESUME ")
        != [
            {
                "epoch": count,
                "skip_local_steps": 0,
                "global_step": plan["total_updates"],
                "saved": initial,
            }
        ]
        or events("BEVERIN_PENDING_VALIDATION ") != [{"epoch": count - 1}]
        or events("BEVERIN_EPOCH_VALIDATION ")
        != [{"epoch": count - 1, "metrics": result["validation"]}]
    ):
        raise ValueError("missing or repeated final validation or incorrect resume")
    return result
