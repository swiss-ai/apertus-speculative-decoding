"""Freeze the data treatment and realized training budget of the two 70B exports."""

import json
import re
from pathlib import Path

from .workloads import file_sha256

TREATMENTS = ("on-only", "mixed")
HASH_FIELDS = (
    "dataset_manifest_sha256",
    "heldout_split_sha256",
    "checkpoint_sha256",
    "weight_file_sha256",
)
COUNT_FIELDS = (
    "actual_optimizer_steps",
    "supervised_tokens",
    "on_examples",
    "off_examples",
    "on_tokens",
    "off_tokens",
)
EXPORT_FIELDS = ("arm", "epochs_completed", "target_revision", *HASH_FIELDS, *COUNT_FIELDS)


def freeze_exports(parent: Path, target_revision: str) -> dict:
    heads = {}
    for arm in TREATMENTS:
        folder = (parent / arm).resolve()
        receipt = folder / "training-receipt.json"
        raw = json.loads(receipt.read_text())
        training = {key: raw[key] for key in EXPORT_FIELDS}
        if training["arm"] != arm or training["target_revision"] != target_revision:
            raise ValueError(f"{arm}: export treatment or target mismatches training")
        for key in HASH_FIELDS:
            if not re.fullmatch(r"[0-9a-f]{64}", training[key]):
                raise ValueError(f"{arm}: invalid {key}")
        for key in COUNT_FIELDS:
            if type(training[key]) is not int or training[key] < 0:
                raise ValueError(f"{arm}: invalid consumed count {key}")
        if (
            training["epochs_completed"] != 1
            or training["actual_optimizer_steps"] < 1
            or training["on_examples"] < 1
            or training["on_tokens"] < 1
            or (training["off_examples"] > 0) != (arm == "mixed")
            or (training["off_tokens"] > 0) != (arm == "mixed")
            or training["off_tokens"] + training["on_tokens"] != training["supervised_tokens"]
        ):
            raise ValueError(f"{arm}: training epoch, mode counts or supervision do not reconcile")
        heads[arm] = {
            "path": str(folder),
            "checkpoint_sha256": training["checkpoint_sha256"],
            "training_receipt_sha256": file_sha256(receipt),
            "training": training,
        }
    for key in ("heldout_split_sha256", "actual_optimizer_steps", "supervised_tokens"):
        if heads["on-only"]["training"][key] != heads["mixed"]["training"][key]:
            raise ValueError(f"trained heads disagree on {key}")
    examples = [
        entry["training"]["on_examples"] + entry["training"]["off_examples"]
        for entry in heads.values()
    ]
    if examples[0] != examples[1]:
        raise ValueError("trained heads consumed different numbers of examples")
    return heads
