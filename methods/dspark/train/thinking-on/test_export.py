import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from export_training import audit_consumption


class ExportTest(unittest.TestCase):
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
                        {"step": 1, "rank": rank, "counts": counts[rank].tolist(), "fingerprint": h}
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
