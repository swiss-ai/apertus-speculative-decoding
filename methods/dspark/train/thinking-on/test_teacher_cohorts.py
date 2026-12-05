import json
import tempfile
import unittest
from pathlib import Path

from assemble_cohorts import strata
from teacher_cohorts import (
    RUNTIME_FIELDS,
    expected_part_runtime,
    file_hash,
    pilot_rows,
    publish,
    weight_hashes,
)


class TeacherCohortTest(unittest.TestCase):
    def test_unadmitted_backend_cannot_enter_legacy_or_transferred_part(self):
        with tempfile.TemporaryDirectory() as td:
            data = Path(td)
            base = dict.fromkeys(RUNTIME_FIELDS, "clariden")
            base.update(mode="on", context_length=262144)
            publish(data / "control/pilot-admitted.json", {"fingerprint": base})
            self.assertEqual(expected_part_runtime(data, 0, base)[0], "clariden")
            with self.assertRaisesRegex(ValueError, "admitted clariden"):
                expected_part_runtime(data, 0, dict(base, image_sha256="amd"))
            self.assertFalse((data / "teacher-handoff").exists())

    def test_native_token_and_seed_evidence_detects_corrupted_pilot_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            file = root / "attempt-1-17.jsonl"
            with file.open("w") as f:
                for i in range(192):
                    key = f"opb-{i:07d}"
                    rows = [
                        {
                            "id": f"{key}_gen{t}",
                            "status": "generated",
                            "seed": i + t,
                            "input_ids": [3, 6, 9],
                            "prompt_tokens": 2,
                        }
                        for t in range(2 if i < 68 else 1)
                    ]
                    f.write(json.dumps({"primary_id": key, "rows": rows, "contract": "c"}) + "\n")
            ready = {
                "attempts": {file.name: {"bytes": file.stat().st_size, "sha256": file_hash(file)}},
                "contract": "c",
            }
            first, seeds = pilot_rows(root, ready)
            self.assertEqual((len(first), len(seeds)), (192, 260))
            self.assertEqual(first["opb-0000191"], [3, 6])
            data = file.read_bytes().replace(b"[3, 6, 9]", b"[4, 6, 9]", 1)
            file.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "changed since sealing"):
                pilot_rows(root, ready)

    def test_source_hardware_strata_follow_original_ids_even_when_mixed_uses_off(self):
        with tempfile.TemporaryDirectory() as td:
            allocation = Path(td) / "allocation.tsv"
            allocation.write_text(
                "split\ton_mode\ton_id\tmix_mode\tmix_id\ton_input\ton_prompt\tmix_input\tmix_prompt\n"
                "train\ton\topb-0000003_gen0\toff\topb-0000003_gen0\t10\t4\t9\t4\n"
                "train\ton\topb-0000004_gen0\ton\topb-0000004_gen0\t11\t2\t11\t2\n"
            )
            c = {
                "parts": [
                    {
                        "teacher_cluster": "clariden",
                        "first_id": "opb-0000000",
                        "last_id": "opb-0000003",
                    },
                    {
                        "teacher_cluster": "beverin",
                        "first_id": "opb-0000004",
                        "last_id": "opb-0000005",
                    },
                ]
            }
            table = strata(allocation, c)
            self.assertEqual(table["train/mixed/clariden/off"]["supervised_tokens"], 5)
            self.assertEqual(table["train/on-only/beverin/on"]["examples"], 1)

    def test_weight_join_uses_real_model_shards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "runtime-sha256.txt").write_text(
                "a" * 64 + "  /model/weights-1.safetensors\n" + "b" * 64 + "  /backend/model.py\n"
            )
            self.assertEqual(weight_hashes(root), {"weights-1.safetensors": "a" * 64})

    def test_raw_ready_and_context_do_not_admit_a_failed_beverin_pilot(self):
        from teacher_cohorts import completed_pilot

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            launch = root / "launch-71"
            launch.mkdir()
            files = {}
            for name in (
                "native-context.json",
                "runtime-sha256.txt",
                "runtime.json",
                "environment.toml",
                "run.txt",
                "serve-command.txt",
                "client-command.txt",
            ):
                path = launch / name
                path.write_text("test")
                files["launch-71/" + name] = file_hash(path)
            first = root / "native-probe-71-001.json"
            first.write_text("[]")
            files[first.name] = file_hash(first)
            ready = {"contract": "c", "source_sha256": "s"}
            publish(root / "READY.json", ready)
            with self.assertRaises(FileNotFoundError):
                completed_pilot(root, "71", "r", ready)
            proof = {
                "schema": "beverin-native-teacher-pilot-v1",
                "job": "71",
                "revision": "r",
                "source_sha256": "s",
                "contract": "c",
                "ready_sha256": file_hash(root / "READY.json"),
                "native_context_sha256": files["launch-71/native-context.json"],
                "runtime_sha256": files["launch-71/runtime-sha256.txt"],
                "files": files,
            }
            publish(root / "PILOT_COMPLETE.json", proof)
            with self.assertRaisesRegex(ValueError, "Slurm accounting"):
                completed_pilot(
                    root, "71", "r", ready, lambda _: b"alps-beverin|71|FAILED|1:0|mi300|infra01\n"
                )
            self.assertEqual(
                completed_pilot(
                    root,
                    "71",
                    "r",
                    ready,
                    lambda _: b"alps-beverin|71|COMPLETED|0:0|mi300|infra01\n",
                )["pilot_completion_schema"],
                proof["schema"],
            )
