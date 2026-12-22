"""Verify the launch on the login host (Python 3.6) and the actual inputs on a compute node."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from pilot_gate import file_hash
from smoke_binding import trainer_identity

CODE = Path(__file__).resolve().parents[4]
PLAN = CODE / "experiments/train-70b/dspark-thinking-on-10ep-20261219/schedule.json"
ASSEMBLY = "a35f5bda41ba0435e5af4d51d4d067c7ab3d0228fe9ff438c6aaa3e8a8e746df"
FINGERPRINT = "4896d472e36b35445c18c302b94b043a690a0b8096a5d1c244e34614e5fd60eb"
SLOT = 17729
ROW = 1337381


def read(path):
    return json.loads(path.read_text())


def verify_source(data):
    payload = file_hash(CODE / "PAYLOAD.sha256")
    if payload != os.environ["DSPARK_TEN_PAYLOAD"]:
        raise ValueError("training payload differs from submission")
    subprocess.run(["sha256sum", "--quiet", "-c", "PAYLOAD.sha256"], cwd=str(CODE), check=True)
    trainer = Path(os.environ["SPECULATORS"])
    identity = trainer_identity(trainer)
    if subprocess.check_output(["git", "-C", str(trainer), "ls-files", "--deleted"]):
        raise ValueError("missing tracked trainer files")
    plan = read(PLAN)
    assembly = data.parent / "comparison.json"
    report = read(assembly)
    manifest = data / "dataset-manifest.json"
    if (
        file_hash(assembly) != ASSEMBLY
        or file_hash(PLAN) != "05923c0044741c44d03e22f934686aca2ec378a5877e4cbd9067c602356be584"
        or data.name != plan["arm"]
        or Path(os.environ["DSPARK_TRAIN_PACKS"]) != data / "training-packs.npz"
        or file_hash(manifest) != plan["dataset_manifest_sha256"]
        or file_hash(data.parent / "heldout-conversations.txt") != plan["heldout_split_sha256"]
        or read(manifest)["training-packs.npz"] != plan["training_packs_sha256"]
        or report["model_revision"] != plan["target_revision"]
        or report["train_data_ratio"] != 0.8336774347316372
        or report["validation_rows"] != plan["validation_rows_per_epoch"]
        or not all((data / name).is_file() for name in read(manifest))
    ):
        raise ValueError("unexpected dataset, target or schedule")
    return {
        "payload_sha256": payload,
        "trainer": identity,
        "plan_sha256": file_hash(PLAN),
        "revision": (CODE / "REVISION").read_text().strip(),
    }


def boundary_row(data, output):
    import numpy as np
    from datasets import load_from_disk
    from epoch_order import pack_ids, pinned_schedule

    plan = pinned_schedule()
    if any(file_hash(data / name) != h for name, h in read(data / "dataset-manifest.json").items()):
        raise ValueError("Arrow data or packs differ from their frozen manifest")
    dataset = load_from_disk(str(data))
    report = read(data.parent / "comparison.json")
    if len(dataset) != report["train_rows"] + report["validation_rows"]:
        raise ValueError("training or held-out population changed")
    with np.load(data / "training-packs.npz", allow_pickle=False) as packs:
        order = pack_ids(plan, int(packs["replicas"]), len(packs["hashes"]))
        lo, hi = packs["offsets"][SLOT : SLOT + 2]
        if (
            order[9303, 27] != SLOT
            or packs["indices"][lo:hi].tolist() != [ROW]
            or packs["hashes"][SLOT].decode() != FINGERPRINT
            or packs["dataset_modes"].any()
        ):
            raise ValueError("unexpected full-length pack or thinking-off training data")
    row = dataset[ROW]
    tokens, mask = row["input_ids"], row["loss_mask"]
    fp = hashlib.sha256(np.asarray(tokens, dtype="<i4").tobytes() + bytes(mask))
    if len(tokens) != 8192 or len(mask) != 8192 or fp.hexdigest() != FINGERPRINT:
        raise ValueError("exact 8192-token replay row does not match")
    # Created by mktemp on the same node. Only its digest leaves /tmp.
    output.write_text(json.dumps(dict(row, id=ROW)) + "\n")


def admit(data, folder):
    result = verify_source(data)
    smoke = read(folder / "synthetic/result.json")
    if smoke != {
        "complete": True,
        "validated_epochs": 10,
        "resume_steps": [5, 12, 17, 120],
        "verified_rank_updates": 120,
    }:
        raise ValueError("no complete trainer smoke in this allocation")
    check = folder / "boundary-check.log"
    text = check.read_text()
    if (
        not text.rstrip().endswith("HS_CHECK_OK")
        or "row 1337381: shape (8192, 6, 8192)" not in text
        or "ids True finite True" not in text
    ):
        raise ValueError("full-length hidden-state replay did not pass")
    result.update(
        job_id=os.environ["SLURM_JOB_ID"],
        smoke=smoke,
        boundary_pack=SLOT,
        fingerprint=FINGERPRINT,
        replay_sha256=file_hash(check),
        launch_sha256=file_hash(folder / "launch.sbatch"),
        container_sha256=(folder / "container.sha256").read_text().split()[0],
    )
    with (folder / "runtime-admission.json").open("x") as stream:
        print(json.dumps(result, indent=2, sort_keys=True), file=stream)
    print("DSPARK_TEN_PREFLIGHT_OK", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["source", "boundary", "admit"])
    parser.add_argument("--row", type=Path)
    args = parser.parse_args()
    inputs = Path(os.environ["DATA"])
    if args.mode == "source":
        print(json.dumps(verify_source(inputs)))
    elif args.mode == "boundary":
        boundary_row(inputs, args.row)
    else:
        admit(inputs, Path(os.environ["BEVERIN_DEPLOYMENT"]))
