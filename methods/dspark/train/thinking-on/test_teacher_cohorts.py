import tempfile
import unittest
from pathlib import Path

from assemble_cohorts import strata
from teacher_cohorts import (
    RUNTIME_FIELDS,
    expected_part_runtime,
    file_hash,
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

    def test_native_admission_needs_final_paired_digest_and_successful_amd_allocation(self):
        from teacher_cohorts import AMD_FIELDS, verified_comparison

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ref = root / "old"
            amd = root / "new"
            launch = amd / "launch-71"
            launch.mkdir(parents=True)
            source = root / "source/prompts/parts/part-000.jsonl"
            source.parent.mkdir(parents=True)
            source.write_text("s")
            fields = {k: k for k in ("image_sha256", "client_sha256") + AMD_FIELDS}
            settings = {"source_sha256": file_hash(source), "covered_ids_sha256": "ids"}
            for folder, job in ((ref, "4107741"), (amd, "71")):
                publish(folder / "READY.json", dict(fields, job=job, **settings))
            for n in ("runtime-sha256.txt", "native-context.json"):
                (launch / n).write_text("evidence")
            cert = {
                "job": "71",
                "revision": "rev",
                "ready_sha256": file_hash(amd / "READY.json"),
                "schema": "beverin-native-teacher-pilot-v1",
                "runtime_sha256": file_hash(launch / "runtime-sha256.txt"),
                "native_context_sha256": file_hash(launch / "native-context.json"),
            }
            publish(amd / "PILOT_COMPLETE.json", cert)
            with self.assertRaises(FileNotFoundError):
                verified_comparison(root, ref, amd, "71", "rev")
            run = {
                "job": "71",
                "ready_sha256": file_hash(amd / "READY.json"),
                "pilot_complete_sha256": file_hash(amd / "PILOT_COMPLETE.json"),
                **fields,
            }
            aggregate = {
                "coverage": {
                    "conversations": 192,
                    "turns": 260,
                    "first_turn_exact_prompt_tokens": 192,
                    "both_generated_with_verified_seeds": 260,
                },
                "common_settings": settings,
                "runs": {
                    "beverin": run,
                    "clariden": {"job": "4107741", "ready_sha256": file_hash(ref / "READY.json")},
                },
            }
            paired = root / "teacher-handoff/pilots/71/paired-platform.json"
            publish(paired, aggregate)
            with self.assertRaisesRegex(ValueError, "Slurm accounting"):
                verified_comparison(
                    root,
                    ref,
                    amd,
                    "71",
                    "rev",
                    lambda _: b"alps-beverin|71|FAILED|1:0|mi300|infra01",
                )

            def ok(_):
                return b"alps-beverin|71|COMPLETED|0:0|mi300|infra01"

            self.assertEqual(
                verified_comparison(root, ref, amd, "71", "rev", ok)["paired_analysis_sha256"],
                file_hash(paired),
            )
            (launch / "native-context.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "long-context evidence"):
                verified_comparison(root, ref, amd, "71", "rev", ok)
