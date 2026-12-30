"""Verify the launch on the login host (Python 3.6) and the actual inputs on a compute node."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from pilot_gate import file_hash
from smoke_binding import trainer_identity

CODE = Path(__file__).resolve().parents[4]
PLAN = CODE / "experiments/train-70b/dspark-thinking-on-10ep-20261219/schedule.json"
ASSEMBLY = "a35f5bda41ba0435e5af4d51d4d067c7ab3d0228fe9ff438c6aaa3e8a8e746df"
FINGERPRINT = "4896d472e36b35445c18c302b94b043a690a0b8096a5d1c244e34614e5fd60eb"
RECOVERY = "clariden-recovery-4346115-08569c9035ca7242db0f4975b7b74e8d503bd721"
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


def active_marker(root, previous, step, plan):
    from checkpoint_layout import list_verified
    from epoch_results import CHECKPOINT_FILES, check_state

    live = root / "0"
    marker = check_state(live, step, plan)
    verified = list_verified(str(root))
    if (
        not verified
        or verified[-1][:2] != (step, str(live))
        or any(p.name.isdigit() and p != live for p in root.iterdir())
        or (root / "numerical-failure.json").exists()
        or marker["job_id"] != previous
    ):
        raise ValueError("unexpected active checkpoint")
    for name in CHECKPOINT_FILES:
        f = live / name
        if not f.stat().st_size == marker["files"][name] > 0 or f.is_symlink():
            raise ValueError("checkpoint size or path changed for " + name)
    return marker


def verify_resume(run, previous, step, stop, scan_hash, *, full):
    """Compare the live checkpoint to the last audit. Hash large files on the batch node."""
    sys.path.insert(0, str(CODE / "methods/dspark/beverin"))
    from epoch_results import CHECKPOINT_FILES, pinned_schedule

    plan = pinned_schedule()
    total, epoch = plan["total_updates"], plan["updates_per_epoch"]
    if not 0 < step < total or not (
        (step < stop < total and stop % epoch) or (stop == 0 and step >= total - epoch)
    ):
        raise ValueError("invalid continuation range or premature stop at validation")
    root = run / "checkpoints"
    live = root / "0"
    dep = run / "deployments" / previous
    path = dep / "finiteness-scan.json"
    if file_hash(path) != scan_hash:
        raise ValueError("previous scan digest changed")
    scan = read(path)
    audit = read(dep / "job-audit.json")
    marker = active_marker(root, previous, step, plan)
    if (
        audit["job_id"] != previous
        or audit["run_id"] != run.name
        or audit["status"] != "ok"
        or audit["errors"]
        or audit["return_code"] != 0
        or audit["final_state"] != read(live / "training_state.json")
        or scan["finite"] is not True
        or scan["checkpoint"] != str(live)
        or scan["verified_finite_marker"] != marker
        or set(scan["sha256"]) != set(CHECKPOINT_FILES)
    ):
        raise ValueError("resume does not match the audited checkpoint")
    # The original pilot predates scan_job_id. Its receipt pins the scan directly.
    pilot = previous == "818837"
    receipts = read(dep / ("pilot-receipts.json" if pilot else "segment-receipts.json"))
    if (
        (pilot and (step != 640 or not receipts["requested_stop_reached"]))
        or (not pilot and scan["scan_job_id"] != previous)
        or receipts["job_id"] != previous
        or receipts["global_step"] != step
        or receipts["scan_sha256"] != scan_hash
        or receipts["verified_rank_updates"] != step * plan["ranks"]
        or receipts["off_examples"]
        or receipts["off_tokens"]
        or receipts["off_sampled_anchors"]
    ):
        raise ValueError("incomplete receipts or mismatched scan")
    if (
        receipts.get("initial_step") == 21993
        or audit.get("initial_state", {}).get("global_step") == 21993
    ):
        sys.path.insert(0, str(PLAN.parent))
        from beverin_return import verify_exit

        verify_exit(dep, receipts, full=full)
    for name in CHECKPOINT_FILES:
        f = live / name
        if (full or name not in ("model.safetensors", "optimizer_state_dict.pt")) and (
            file_hash(f) != scan["sha256"][name]
        ):
            raise ValueError("checkpoint digest changed for " + name)
    return {
        "job_id": previous,
        "step": step,
        "stop": stop,
        "scan_sha256": scan_hash,
        "learning_rates": marker["learning_rates"],
        "all_files_hashed": full,
    }


def verify_refusal(run, previous, step, stop, refused, *, full, pending_script=None):
    """Require a validation job that cannot train from this audited early stop."""
    from ten_dependency import (
        batch_exports,
        checked_predecessor,
        covers_validation_start,
        forecast,
        pinned_schedule,
    )

    study = run.parents[2]
    if study.name == RECOVERY:
        study = study.parent
    submission = study / f"after-{previous}"
    result = read(submission / "sbatch-result.json")
    args = read(submission / "sbatch-argv.json")
    log = run.parents[1] / "logs" / f"dspark-70b-{run.name}-{refused}.out"
    script = Path(args["argv"][-1])
    if (
        result["returncode"] != 0
        or result["stdout"].strip() != refused
        or result["tag"] != args["tag"]
        or f"--dependency=afterok:{previous}" not in args["argv"]
        or (run / "deployments" / refused).exists()
    ):
        raise ValueError("missing evidence of a refused validation job")
    if pending_script is not None and pending_script != args["script_sha256"]:
        raise ValueError("pending validation script differs from the submission")
    if pending_script is None or log.exists():
        refusal = "ValueError: predecessor evidence does not match the dependency"
        if refusal not in log.read_text().splitlines():
            raise ValueError("validation job did not refuse its predecessor")
    elif full:
        # A job cancelled before allocation has no batch log. Require Slurm
        # evidence that it never received any nodes before accepting that case.
        history = subprocess.check_output(
            ["sacct", "-nPX", "-j", refused, "-o", "JobID,State%60,AllocNodes,ElapsedRaw"]
        )
        job, state, nodes, elapsed = history.decode().strip().split("|")
        if job != refused or state.split()[0] != "CANCELLED" or nodes != "0" or elapsed != "0":
            raise ValueError("missing proof that the pending validation never started")
    # The pending form uses Slurm afterany. Neither path can proceed if that
    # job created a deployment or the original checkpoint has advanced.
    exports = batch_exports(script.read_bytes(), args["script_sha256"])
    dep = run / "deployments" / previous
    target, planned, _ = forecast(
        (dep / "launch.sbatch").read_bytes(),
        exports["DSPARK_TEN_PARENT_SCRIPT"],
        run,
        validation_hash=exports["DSPARK_TEN_LAST_VALIDATION"],
        check_weights=full,
    )
    epoch = pinned_schedule()["updates_per_epoch"]
    saved, _ = checked_predecessor(dep, exports["DSPARK_TEN_PARENT_SCRIPT"], target)
    if (
        exports["RUN_ID"] != run.name
        or exports["DSPARK_TEN_PREVIOUS"] != previous
        or int(exports["BEVERIN_SEGMENT_STEPS"]) != planned
        or saved != step
        or stop // epoch != planned // epoch
        or not step < target < stop
        or covers_validation_start(target, step)
        or stop - step > planned - target
    ):
        raise ValueError("expected an early predecessor stop and a new validation window")


def verify_pending_final(run, previous, marker_hash):
    """Accept only an interrupted final pass over a verified, fully trained checkpoint."""
    sys.path.insert(0, str(CODE / "methods/dspark/beverin"))
    from epoch_results import CHECKPOINT_FILES, checked_validation, pinned_schedule

    plan = pinned_schedule()
    root = run / "checkpoints"
    live = root / "0"
    last = len(plan["epochs"]) - 1
    archive = root / "epochs" / f"epoch-{last}"
    step = plan["total_updates"]
    marker = active_marker(root, previous, step, plan)
    if (
        file_hash(live / "verified-finite.json") != marker_hash
        or set(marker.get("sha256", {})) != set(CHECKPOINT_FILES)
        or (archive / "validation.json").exists()
        or (archive / "val_metrics.json").exists()
        or (live / "val_metrics.json").exists()
    ):
        raise ValueError("no pending validation for this final checkpoint")
    for name in ("model.safetensors", "training_state.json", "verified-finite.json", "config.json"):
        if (archive / name).exists() and not (live / name).samefile(archive / name):
            raise ValueError("different archived checkpoint at the final epoch")
    for index in range(last):
        checked_validation(root / "epochs" / f"epoch-{index}", index, plan, check_weights=False)
    return {"job_id": previous, "step": step, "marker_sha256": marker_hash, "validation_only": True}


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
    parser.add_argument("mode", choices=["source", "resume", "validate-final", "boundary", "admit"])
    parser.add_argument("--hash", action="store_true")
    parser.add_argument("--row", type=Path)
    args = parser.parse_args()
    inputs = Path(os.environ["DATA"])
    if args.mode == "source":
        print(json.dumps(verify_source(inputs)))
    elif args.mode == "resume":
        run = Path(os.environ["WORK"]) / "runs" / os.environ["RUN_ID"]
        previous = os.environ["DSPARK_TEN_PREVIOUS"]
        verify = verify_resume
        if previous == "4346115":
            sys.path[:0] = [str(PLAN.parent), str(CODE / "methods/dspark/beverin")]
            from beverin_return import verify_return

            verify = verify_return
        result = verify(
            run,
            previous,
            int(os.environ["DSPARK_TEN_FROM"]),
            int(os.environ["BEVERIN_SEGMENT_STEPS"]),
            os.environ["DSPARK_TEN_SCAN"],
            full=args.hash,
        )
        if "DSPARK_TEN_REFUSED" in os.environ:
            verify_refusal(
                run,
                result["job_id"],
                result["step"],
                result["stop"],
                os.environ["DSPARK_TEN_REFUSED"],
                full=args.hash,
                pending_script=os.environ.get("DSPARK_TEN_PENDING_SCRIPT"),
            )
        print("DSPARK_TEN_RESUME_OK", json.dumps(result, sort_keys=True))
    elif args.mode == "validate-final":
        result = verify_pending_final(
            Path(os.environ["WORK"]) / "runs" / os.environ["RUN_ID"],
            os.environ["DSPARK_TEN_PREVIOUS"],
            os.environ["DSPARK_TEN_FINAL_MARKER"],
        )
        print("DSPARK_TEN_PENDING_VALIDATION", json.dumps(result, sort_keys=True))
    elif args.mode == "boundary":
        boundary_row(inputs, args.row)
    else:
        admit(inputs, Path(os.environ["BEVERIN_DEPLOYMENT"]))
