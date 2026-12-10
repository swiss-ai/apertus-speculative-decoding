"""Verify playback normalization and the serving profile's frozen input receipt."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from check_profile_replay import capped_completion, fit_receipt
from engine_probe import digest
from profile_audit import WORKLOADS, audit_profile, corpus_record, sha256
from verify_serving_cohorts import verify


class ProfileAuditTests(unittest.TestCase):
    def test_selection_receipt_must_match_immutable_cohort_archive(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            hashes = {f"4b-all-{workload}-cohorts.jsonl": "sealed" for workload in WORKLOADS}
            receipt = root / "receipt.json"
            receipt.write_text(json.dumps({"development_cohort_sha256": hashes}))
            manifest = root / "archive-files.sha256"
            manifest.write_text(
                "".join(f"{digest}  ./freeze/{path}\n" for path, digest in hashes.items())
            )
            verified = verify(receipt, manifest, sha256(manifest), "4b", "development")
            self.assertEqual(len(verified["verified_cohorts"]), 2)
            hashes[next(iter(hashes))] = "replaced"
            receipt.write_text(json.dumps({"development_cohort_sha256": hashes}))
            with self.assertRaisesRegex(ValueError, "differ from immutable archive"):
                verify(receipt, manifest, sha256(manifest), "4b", "development")

    def test_capped_reference_stop_and_tokens(self):
        case = {"token_ids": [7, 9], "finish_reason": "stop"}
        self.assertEqual(capped_completion(case, 1, [9], False), (digest([7]), "length"))
        self.assertEqual(capped_completion(case, 2, [9], False), (digest([7, 9]), "stop"))
        self.assertEqual(capped_completion(case, 2, [9], True), (digest([7, 9]), "length"))
        self.assertIsNone(capped_completion(case, 3, [9], True))

    def test_diagnostic_fit_verifies_fold_final_and_used_archived_weights(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            fit = root / "final"
            fit.mkdir()
            for name in ("folds.json", "summary.json", "archived.pt", "final/baselines.npz"):
                (root / name).write_text(name)
            frozen = {
                "folds_sha256": sha256(root / "folds.json"),
                "fit_summary_sha256": sha256(root / "summary.json"),
                "checkpoint_sha256": {
                    name: sha256(root / name) for name in ("archived.pt", "final/baselines.npz")
                },
                "checkpoint_directory": "/frozen/final",
            }
            receipt = fit_receipt(fit, frozen, "archived_dscale")
            self.assertEqual(receipt["fit_directory"], str(fit))
            self.assertIn("archived.pt", receipt["verified_hashes"])
            (root / "archived.pt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "archived.pt"):
                fit_receipt(fit, frozen, "archived_dscale")
            fit_receipt(fit, frozen, "calibrated_confidence")

    def test_audit_rejects_replaced_runtime_weights_and_development_rows(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)

            def save(name, data):
                path = root / name
                path.write_text(json.dumps(data) + "\n")
                return path

            metadata = dict(
                candidate="calibrated_confidence",
                fit_directory="/fit/4b/final",
                fit_files={"baselines.npz": "frozen-baselines"},
                archived_smoke=False,
                projection_sha256="frozen-projection",
                phase_instrumentation=True,
                ignore_eos=False,
                eos_token_ids=[9, 10],
            )
            args = SimpleNamespace(profile=root / "costs.jsonl")
            rows = [{"id": "frozen-example", "prompt_ids": [4, 5]}]
            paths = {w: save(w + ".jsonl", rows[0]) for w in WORKLOADS}
            metadata["development"] = {w: corpus_record(path, rows) for w, path in paths.items()}
            split = {
                "splits": {"development": {"4b": {w: [digest([4, 5])] for w in WORKLOADS}}},
                "task_ids": {"development": {w: ["frozen-example"] for w in WORKLOADS}},
            }
            args.split_manifest = save("split.json", split)
            args.study_freeze = save(
                "freeze.json",
                {
                    "evaluation": "confirmation",
                    "split_manifest_sha256": sha256(args.split_manifest),
                    "models": {
                        "4b": {
                            "candidate": metadata["candidate"],
                            "checkpoint_directory": metadata["fit_directory"],
                            "checkpoint_sha256": {"final/baselines.npz": "frozen-baselines"},
                        }
                    },
                },
            )
            runtime = {
                "gpu_uuid": "same-device",
                "target": "/target/4b",
                "head": "/draft/4b",
                "engine": "test-build",
                "torch": "test-torch",
                "image_sha256": "image",
                "target_manifest_sha256": "target-sha",
                "draft_manifest_sha256": "draft-sha",
            }
            metadata["runtime"] = runtime.copy()
            args.compatibility = save("compatibility.json", {"4b": {"runtime": runtime}})
            args.contract = save(
                "contract.json",
                {
                    "target": {"tokens": {"generation_eos_token_id": [9, 10]}},
                    "source": {"authorized_checkpoint": runtime["target"]},
                },
            )
            metadata["contract_sha256"] = sha256(args.contract)
            args.projection_manifest = root / "projections.sha256"
            args.projection_manifest.write_text(
                "frozen-projection  4b/math-gsm8k/projections.npz\n"
            )
            candidate = metadata["candidate"]
            with patch(
                "profile_audit.PROJECTION_MANIFEST_SHA256", sha256(args.projection_manifest)
            ):
                save("metadata.json", metadata)
                receipt, prompts, _ = audit_profile(args, "4b", candidate)
                self.assertEqual(receipt["runtime"]["gpu_uuid"], "same-device")
                self.assertEqual(prompts[WORKLOADS[0]], [digest([4, 5])])
                metadata["fit_directory"] = "/capstor/identical-copy/4b/final"
                save("metadata.json", metadata)
                copied, _, _ = audit_profile(args, "4b", candidate)
                self.assertEqual(copied["measured_fit_directory"], metadata["fit_directory"])
                self.assertEqual(copied["frozen_checkpoint_directory"], "/fit/4b/final")

                metadata["runtime"]["gpu_uuid"] = "other-device"
                save("metadata.json", metadata)
                with self.assertRaisesRegex(ValueError, "same-physical-GPU"):
                    audit_profile(args, "4b", candidate)
                metadata["runtime"]["gpu_uuid"] = "same-device"
                metadata["fit_files"]["baselines.npz"] = "replaced"
                save("metadata.json", metadata)
                with self.assertRaisesRegex(ValueError, "checkpoint differs"):
                    audit_profile(args, "4b", candidate)
                metadata["fit_files"]["baselines.npz"] = "frozen-baselines"
                save("metadata.json", metadata)
                save(WORKLOADS[0] + ".jsonl", {"id": "new", "prompt_ids": [4, 5]})
                with self.assertRaisesRegex(ValueError, "corpus differs"):
                    audit_profile(args, "4b", candidate)


if __name__ == "__main__":
    unittest.main()
