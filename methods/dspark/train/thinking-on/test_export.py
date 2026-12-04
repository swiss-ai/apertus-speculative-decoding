import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from export_training import audit_consumption, verified_final_scan
from regenerate import digest


class ExportTest(unittest.TestCase):
    def test_same_size_weight_substitution_after_finite_scan_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ckpt = root / "checkpoints" / "0"
            ckpt.mkdir(parents=True)
            job = root / "deployments" / "111"
            job.mkdir(parents=True)
            marker = {"finite": True, "global_step": 2}
            (ckpt / "verified-finite.json").write_text(json.dumps(marker))
            names = ("model.safetensors", "config.json", "training_state.json")
            for name in names:
                (ckpt / name).write_text("aaa")
            scan = {
                "finite": True,
                "verified_finite_marker": marker,
                "checkpoint": str(ckpt),
                "sha256": {name: digest(ckpt / name) for name in names},
            }
            (job / "finiteness-scan.json").write_text(json.dumps(scan))
            path, hashes = verified_final_scan(job.parent, ckpt, 2)
            self.assertEqual(hashes["model.safetensors"], scan["sha256"]["model.safetensors"])
            self.assertEqual(path.parent, job)
            (ckpt / "model.safetensors").write_text("aab")
            with self.assertRaisesRegex(ValueError, "independent final scan"):
                verified_final_scan(job.parent, ckpt, 2)

    def test_only_verified_successful_optimizer_batches_count(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            job = root / "123"
            job.mkdir()
            counts = np.array([[1, 0, 6, 0, 9, 1, 1, 1], [0, 1, 0, 3, 5, 0, 0, 1]])
            path = root / "packs.npz"
            np.savez(path, counts=counts, hashes=np.asarray(["ab", "cd"], dtype="S64"), replicas=2)
            log = job / "consumed-rank000-pid1.jsonl"

            def receipt(rank, h):
                return (
                    json.dumps(
                        {
                            "step": 1,
                            "rank": rank,
                            "counts": counts[rank].tolist(),
                            "fingerprint": h,
                            "on_anchors": int(rank == 0),
                            "off_anchors": int(rank == 1),
                            "completed_unix_ns": 1000 + rank,
                        }
                    )
                    + "\n"
                )

            log.write_text(receipt(0, "ab"))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                audit_consumption(root, path, 1)
            log.write_text(receipt(0, "ab") * 2 + receipt(1, "cd"))
            result = audit_consumption(root, path, 1)
            self.assertEqual(result["on_tokens"] + result["off_tokens"], 9)
            self.assertEqual(result["replayed_rank_updates"], 1)
            log.write_text(receipt(0, "ab") + receipt(1, "wrong"))
            with self.assertRaisesRegex(ValueError, "unrecognized"):
                audit_consumption(root, path, 1)
