"""Publish an immutable head only after finite validation and full optimizer consumption."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from regenerate import MODEL_REVISION, digest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "methods/dspark/beverin"))
from single_epoch import read_completion  # noqa: E402

from apertus_bench.eagle import checkpoint_manifest_sha256  # noqa: E402


def audit_consumption(deployments, packfile, steps, schedule=None):
    with np.load(packfile, allow_pickle=False) as archive:
        counts, hashes, world = archive["counts"], archive["hashes"], int(archive["replicas"])
    if schedule is None:
        order = np.arange(len(hashes))
    else:
        from epoch_order import pack_ids

        if digest(packfile) != schedule["training_packs_sha256"]:
            raise ValueError("training packs changed since scheduling")
        if not 0 < steps <= schedule["total_updates"]:
            raise ValueError("audit position outside the schedule")
        order = pack_ids(schedule, world, len(hashes))[:steps].reshape(-1)
    seen = np.zeros(len(order), dtype=bool)
    repeated = 0
    latest = np.zeros(len(order), dtype=np.int64)
    anchors = np.zeros((len(order), 2), dtype=np.int64)
    for log in sorted(deployments.glob("*/consumed-rank*-pid*.jsonl")):
        with log.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    continue
                r = json.loads(line)
                slot = (r["step"] - 1) * world + r["rank"]
                if not 1 <= r["step"] <= steps or not 0 <= r["rank"] < world or slot >= len(order):
                    raise ValueError(f"unrecognized completed optimizer batch in {log}")
                pack = order[slot]
                if schedule is not None and (
                    r.get("pack_id") != pack
                    or r.get("epoch") != (r["step"] - 1) // schedule["updates_per_epoch"]
                    or not log.name.startswith(f"consumed-rank{r['rank']:03d}-pid")
                ):
                    raise ValueError(f"wrong scheduled pack or rank in {log}")
                if (
                    r["fingerprint"] != hashes[pack].decode()
                    or r["counts"] != counts[pack].tolist()
                ):
                    raise ValueError(f"unrecognized completed optimizer batch in {log}")
                sampled = (r["on_anchors"], r["off_anchors"])
                if (
                    min(sampled) < 0
                    or sum(sampled) > 512
                    or sampled[0] > counts[pack][2]
                    or sampled[1] > counts[pack][3]
                    or (schedule is not None and seen[slot] and tuple(anchors[slot]) != sampled)
                ):
                    raise ValueError("invalid realized anchor count")
                if r["completed_unix_ns"] >= latest[slot]:
                    latest[slot] = r["completed_unix_ns"]
                    anchors[slot] = sampled
                repeated += int(seen[slot])
                seen[slot] = True
    if len(seen) != world * steps or not seen.all():
        raise ValueError(
            f"incomplete actual consumption: {int(seen.sum())} of {world * steps} rank updates"
        )
    names = (
        "on_examples",
        "off_examples",
        "on_tokens",
        "off_tokens",
        "input_tokens",
        "inner_prefix_examples",
        "inner_suffix_examples",
        "terminal_eos_examples",
    )
    epochs = len(order) // len(hashes)
    tail = order[epochs * len(hashes) :]
    totals = counts.sum(axis=0) * epochs + counts[tail].sum(axis=0)
    return {
        **dict(zip(names, totals.tolist(), strict=True)),
        "sampled_anchors": int(anchors.sum()),
        "on_sampled_anchors": int(anchors[:, 0].sum()),
        "off_sampled_anchors": int(anchors[:, 1].sum()),
        "verified_rank_updates": int(seen.sum()),
        "replayed_rank_updates": repeated,
        "replicas": world,
    }


def verified_final_scan(deployments, checkpoint, steps):
    marker = json.loads((checkpoint / "verified-finite.json").read_text())
    if marker["finite"] is not True or marker["global_step"] != steps:
        raise ValueError("checkpoint has no final finite marker at the expected step")
    matches = []
    for path in sorted(deployments.glob("*/finiteness-scan.json")):
        scan = json.loads(path.read_text())
        if (
            Path(scan["checkpoint"]).resolve() == checkpoint.resolve()
            and scan.get("verified_finite_marker") == marker
        ):
            if scan["finite"] is not True:
                raise ValueError(f"final independent checkpoint scan was nonfinite: {path}")
            matches.append((path, scan["sha256"]))
    if not matches:
        raise ValueError("no independent post-training scan of the final checkpoint")
    names = ("config.json", "model.safetensors", "training_state.json")
    actual = {name: digest(checkpoint / name) for name in names}
    if any(any(pins.get(name) != actual[name] for name in names) for _, pins in matches):
        raise ValueError("source checkpoint bytes disagree with the independent final scan")
    return matches[-1][0], actual


def export(campaign, arm, run, ten_epoch=False):
    matched = campaign / "matched"
    report = json.loads((matched / "comparison.json").read_text())
    folder = matched / arm
    expected = json.loads((folder / "dataset-manifest.json").read_text())
    if (
        digest(folder / "dataset-manifest.json") != report["arms"][arm]["dataset_manifest_sha256"]
        or digest(matched / "heldout-conversations.txt") != report["heldout_split_sha256"]
        or any(digest(folder / name) != h for name, h in expected.items())
    ):
        raise ValueError("training corpus or its split manifest changed")
    ckpts = run / "checkpoints"
    plan = None
    epochs = 10 if ten_epoch else 1
    steps = report["expected_optimizer_steps"] * epochs
    if ten_epoch:
        from epoch_results import completion, pinned_schedule

        plan = pinned_schedule()
        if (
            arm != plan["arm"]
            or steps != plan["total_updates"]
            or plan["heldout_split_sha256"] != report["heldout_split_sha256"]
            or plan["dataset_manifest_sha256"] != report["arms"][arm]["dataset_manifest_sha256"]
            or plan["target_revision"] != report["model_revision"]
        ):
            raise ValueError("training campaign differs from the ten-epoch plan")
        complete = completion(ckpts, plan)
        final = campaign / "ten-epoch-dec22/heads" / arm
    else:
        complete = read_completion(ckpts, steps)
        if complete is None:
            raise ValueError("one epoch and finite validation have not completed")
        final = campaign / "heads" / arm
    counts = audit_consumption(run / "deployments", folder / "training-packs.npz", steps, plan)
    if any(
        report["arms"][arm][k] * epochs != v for k, v in counts.items() if k in report["arms"][arm]
    ):
        raise ValueError("actual training consumption disagrees with the matched-corpus contract")
    src = ckpts / "0"
    for name in (
        "train_command.txt",
        "speculators.patch",
        "run.yaml",
    ):
        if not (ckpts / name).is_file():
            raise FileNotFoundError(ckpts / name)
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise FileExistsError(final)
    with tempfile.TemporaryDirectory(dir=final.parent) as stage:
        stage = Path(stage)
        head = stage / "exported"
        scan, scanned_hashes = verified_final_scan(run / "deployments", src, steps)
        proof = ckpts / "single-epoch-complete.json"
        if ten_epoch:
            proof = stage / "ten-epoch-complete.json"
            proof.write_text(json.dumps(complete, sort_keys=True, indent=2) + "\n")
        source_proof = {
            "sha256": {f: scanned_hashes[f] for f in ("config.json", "model.safetensors")},
            "validated_completion_sha256": digest(proof),
            "final_scan_sha256": digest(scan),
        }
        pin = stage / "source-checkpoint-sha256.json"
        pin.write_text(json.dumps(source_proof, indent=2) + "\n")
        subprocess.run(
            [str(ROOT / "methods/dspark/train/export-head.sh"), str(src), str(head), str(pin)],
            check=True,
        )
        head.chmod(0o750)
        if ten_epoch:
            shutil.copyfile(proof, head / proof.name)
            # A worse final loss still belongs to the last epoch.
            metrics = head / "val_metrics.json"
            metrics.unlink(missing_ok=True)
            shutil.copyfile(ckpts / f"epochs/epoch-{epochs - 1}/val_metrics.json", metrics)
        shutil.copyfile(scan, head / "finiteness-scan.json")
        if digest(head / "finiteness-scan.json") != source_proof["final_scan_sha256"]:
            raise ValueError("final scan changed during export")
        shutil.copyfile(matched / "comparison.json", head / "comparison.json")
        shutil.copyfile(folder / "dataset-manifest.json", head / "dataset-manifest.json")
        aggregate = checkpoint_manifest_sha256(head, sorted(head.glob("*.safetensors")))
        receipt = {
            "arm": arm,
            "epochs_completed": epochs,
            "target_revision": MODEL_REVISION,
            "dataset_manifest_sha256": digest(head / "dataset-manifest.json"),
            "checkpoint_sha256": aggregate,
            "weight_file_sha256": source_proof["sha256"]["model.safetensors"],
            "actual_optimizer_steps": complete["global_step"],
            **counts,
            "supervised_tokens": counts["on_tokens"] + counts["off_tokens"],
            "heldout_split_sha256": report["heldout_split_sha256"],
            "packed_padded_tokens": steps * counts["replicas"] * 8192,
            "max_anchors_per_rank_per_update": 512,
            "terminal_eos_retention": 1.0,
            "extra_training_truncation": report["extra_training_truncation"],
            "full_coverage_manifest_sha256": report["on_corpus_coverage_sha256"],
            "comparison_manifest_sha256": digest(head / "comparison.json"),
            "final_scan_sha256": source_proof["final_scan_sha256"],
            "final_scan_file": "finiteness-scan.json",
            "complete_record_sha256": source_proof["validated_completion_sha256"],
            "validation": complete["validation"],
            "job": os.getenv("SLURM_JOB_ID"),
            "training_run": str(run),
            "matched_dataset": str(matched),
            "allocation_sha256": report["allocation_sha256"],
        }
        (head / "training-receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        )
        for path in head.iterdir():
            path.chmod(0o440)
        head.chmod(0o550)
        head.rename(final)
        print(
            json.dumps(
                {
                    "head": str(final),
                    "training_receipt_sha256": digest(final / "training-receipt.json"),
                    "checkpoint_sha256": aggregate,
                }
            )
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--arm", choices=["on-only", "mixed"], required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ten-epoch", action="store_true")
    a = ap.parse_args()
    export(a.campaign, a.arm, a.run, a.ten_epoch)
