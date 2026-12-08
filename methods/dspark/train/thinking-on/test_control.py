import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from control import Driver, atomic, command
from pilot_gate import admit


class ControlTest(unittest.TestCase):
    def test_subprocess_receives_submission_environment(self):
        env = dict(
            os.environ,
            MODE="parts",
            PARTS="3,9",
            CAMPAIGN="/test-campaign",
            REVISION="pin",
            ARM="mixed",
        )
        result = command(
            [
                sys.executable,
                "-c",
                "import os; print(','.join(os.environ[k] for k in "
                "('MODE','PARTS','CAMPAIGN','REVISION','ARM')))",
            ],
            env,
        )
        self.assertEqual(result.strip(), "parts,3,9,/test-campaign,pin,mixed")

    def test_interrupted_submit_reconciles_only_its_unique_tag(self):
        with tempfile.TemporaryDirectory() as temp:
            driver = Driver(SimpleNamespace(campaign=Path(temp), role="clariden"))
            key, tag = "assemble", "opb70-unit-123"
            intent = {"time": 1, "tag": tag, "name": "opb70b-match"}
            driver.intents[key] = intent
            folder = driver.control / "submissions" / tag
            folder.mkdir(parents=True)
            atomic(folder / "intent.json", intent)
            atomic(
                folder / "sbatch-argv.json",
                {"tag": tag, "argv": ["/usr/bin/sbatch", "--comment=" + tag]},
            )
            with patch(
                "control.command", return_value="84|unrelated|sbatch --job-name=opb70b-match"
            ):
                self.assertIn("unconfirmed", driver.submit(key, intent["name"], ["sbatch"], {}))
            self.assertEqual(driver.intents[key], intent)
            with patch("control.command", return_value=f"47_[0-8%3]|{tag}|sbatch"):
                self.assertEqual(
                    driver.submit(key, intent["name"], ["sbatch"], {}), "submitted assemble 47"
                )
            self.assertEqual(driver.history[key][0]["id"], "47")
            atomic(
                folder / "sbatch-result.json",
                {"tag": tag, "returncode": 0, "stdout": "47;clariden\n"},
            )
            driver.history[key] = []
            driver.intents[key] = intent
            with patch(
                "control.command", side_effect=AssertionError("duplicate launch or accounting")
            ):
                self.assertEqual(driver.reconcile(key), "submitted assemble 47")

    def test_cached_admission_cannot_authorize_new_pilot(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            gen = data / "generation" / "pin"
            gen.mkdir(parents=True)
            driver = Driver(
                SimpleNamespace(campaign=data, role="clariden", generation=gen, pilot="442")
            )
            ready = data / "pilots/pin/READY.json"
            ready.parent.mkdir(parents=True)
            atomic(ready, {"job": "999"})
            (gen / "REVISION").write_text("pin")
            with self.assertRaisesRegex(ValueError, "job or generation"):
                admit(data, gen, "pin", {"442"})
            atomic(driver.control / "pilot-admitted.json", {"revision": "old"})
            with (
                patch("control.admit", return_value={"revision": "pin"}),
                self.assertRaisesRegex(ValueError, "cached pilot"),
            ):
                driver.native()

    def test_generation_retries_only_missing_indices_with_positive_terminal_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            driver = Driver(SimpleNamespace(campaign=Path(temp), role="clariden"))
            driver.history.update(
                {
                    "parts:1,2,3,4,6,7,8,9": [{"id": "4108136", "tag": "original"}],
                    "parts:3,4": [{"id": "5000", "tag": "supplemental"}],
                }
            )
            calls = []

            def query(argv):
                calls.append(argv)
                if argv[0] == "squeue":
                    # Only live original element has been renamed and materialized as its own job.
                    self.assertNotIn("-n", argv)
                    self.assertIn("--array", argv)
                    return "4108136|1|PENDING|original\n5000|3|CONFIGURING|supplemental\n"
                return (
                    "4108136_2|FAILED|original|\n4108136_4|TIMEOUT|original|\n"
                    "5000_4|UNKNOWN|supplemental|\n"
                    "4108136_6|FAILED|wrong-tag|sbatch --comment=original\n"
                    "4108136_7|NODE_FAIL||sbatch --comment=original --array=0-255%8 run.sh\n"
                    "4108136_8|NODE_FAIL||\n4108136_9|NODE_FAIL|\n"
                )

            with patch("control.command", side_effect=query):
                self.assertEqual(driver.generation_candidates(list(range(1, 10))), [2, 5, 7])
            self.assertEqual([c[0] for c in calls], ["squeue", "sacct"])

    def test_slurm_only_explicit_terminal_states_can_release_or_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            driver = Driver(SimpleNamespace(campaign=Path(temp), role="beverin"))
            for status in ("CONFIGURING", "REQUEUED", "SIGNALING", "UNKNOWN", "NEW_STATE", ""):
                with self.subTest(status=status), patch("control.command", return_value=status):
                    self.assertIsNone(driver.finished("71"))
            with patch("control.command", side_effect=["CANCELLED by 9\nTIMEOUT", ""]):
                self.assertEqual(driver.finished("71"), ["CANCELLED", "TIMEOUT"])
            with patch("control.command", side_effect=["PREEMPTED", "70\n71\n72"]):
                self.assertIsNone(driver.finished("71"))

    def test_matched_corpus_drains_all_held_tasks_before_both_controllers_exit(self):
        from teacher_cohorts import publish
        from teacher_lease import part_claims

        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            hand = data / "teacher-handoff"
            gen = data / "generation/pin"
            publish(data / "pilots/pin/READY.json", {"job": "442"})
            publish(hand / "batches/t/plan.json", {"batch": "t"})
            for part in (17, 18):
                publish(hand / "claims" / f"part-{part:03d}.json", {"part": part})
            publish(
                data / "matched/comparison.json",
                {
                    "optimization": {
                        "achieved_off_example_fraction": 0.2,
                        "achieved_off_supervision_fraction": 0.2,
                    }
                },
            )
            smoke = data / "smoke"
            publish(smoke / "result.json", {"complete": True})
            src = Driver(
                SimpleNamespace(campaign=data, role="clariden", generation=gen, pilot="442")
            )
            dst = Driver(SimpleNamespace(campaign=data, role="beverin", runtime_smoke=smoke))
            src._pilot_verified = True

            def reconcile_one(driver):
                for part in part_claims(driver.data):
                    if (hand / f"terminal-{part}").exists():
                        publish(hand / "returned" / f"part-{part:03d}.json", {"part": part})
                        break

            with (
                patch("handoff_control.clariden", side_effect=reconcile_one),
                patch("handoff_control.beverin", return_value=None),
                patch.object(dst, "training", return_value="complete"),
                patch("control.command", side_effect=AssertionError("no new allocations")),
            ):
                self.assertIn("waiting", src.native())  # no terminal evidence yet
                (hand / "terminal-17").touch()
                (hand / "terminal-18").touch()
                self.assertIn("waiting", src.native())  # only the first of two went back
                self.assertIn("reconciling", dst.beverin())
                self.assertEqual(src.native(), "complete")
                self.assertEqual(dst.beverin(), "complete")
                self.assertFalse(part_claims(data))

    def test_unfinished_beverin_assembly_does_no_remote_work(self):
        with tempfile.TemporaryDirectory() as temp:
            driver = Driver(SimpleNamespace(campaign=Path(temp), role="beverin"))
            with patch("control.command", side_effect=AssertionError("premature job")):
                self.assertIn("waiting", driver.beverin())

    def test_terminal_numerical_failure_or_unrecognized_job_never_resubmits(self):
        from training_recovery import inspect_run

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoints = root / "checkpoints"
            checkpoints.mkdir()
            self.assertEqual(inspect_run(root, "121", ["FAILED"], 0)["outcome"], "hold")
            atomic(checkpoints / "numerical-failure.json", {"step": 11})
            self.assertEqual(
                inspect_run(root, "121", ["PREEMPTED"], 0)["reason"], "numerical failure"
            )
            (checkpoints / "numerical-failure.json").unlink()
            atomic(checkpoints / "rollback-ledger.json", {"events": [{"kind": "terminal"}]})
            self.assertEqual(
                inspect_run(root, "121", ["TIMEOUT"], 0)["reason"], "terminal rollback entry"
            )

    def test_resume_needs_finite_checkpoint_and_demonstrated_interruption(self):
        from pilot_gate import file_hash
        from training_recovery import inspect_run

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ckpt = root / "checkpoints/0"
            ckpt.mkdir(parents=True)
            state = {"global_step": 7}
            marker = {"finite": True, **state}
            atomic(ckpt / "verified-finite.json", marker)
            atomic(ckpt / "training_state.json", state)
            for name in (
                "model.safetensors",
                "optimizer_state_dict.pt",
                "scheduler_state_dict.pt",
                "config.json",
            ):
                (ckpt / name).write_bytes(b"data")
            self.assertEqual(inspect_run(root, "85", ["NODE_FAIL"], 0)["outcome"], "scan")
            scan = root / "deployments/scan-90/finiteness-scan.json"
            scan.parent.mkdir(parents=True)
            hashes = {
                name: file_hash(ckpt / name)
                for name in (
                    "training_state.json",
                    "model.safetensors",
                    "config.json",
                    "optimizer_state_dict.pt",
                )
            }
            atomic(
                scan,
                {
                    "finite": True,
                    "verified_finite_marker": marker,
                    "checkpoint": str(ckpt),
                    "sha256": hashes,
                },
            )
            self.assertEqual(inspect_run(root, "85", ["NODE_FAIL"], 0)["outcome"], "submit")
            self.assertEqual(inspect_run(root, "85", ["NODE_FAIL"], 2)["outcome"], "hold")
            self.assertEqual(inspect_run(root, "85", ["COMPLETED"], 0)["outcome"], "hold")
            for name in ("model.safetensors", "optimizer_state_dict.pt", "config.json"):
                (ckpt / name).write_bytes(b"evil")
                self.assertEqual(inspect_run(root, "85", ["PREEMPTED"], 0)["outcome"], "hold")
                (ckpt / name).write_bytes(b"data")
            atomic(scan, {"finite": False})
            self.assertEqual(
                inspect_run(root, "85", ["PREEMPTED"], 0)["reason"],
                "nonfinite independent checkpoint scan",
            )

    def test_changed_sampler_hook_invalidates_same_complete_smoke(self):
        from smoke_binding import JOB, SCRIPT, TESTED, verify

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "provenance" / "admit"
            folder.mkdir(parents=True)
            raw = folder.parent / ("receipt-smoke-" + JOB) / "result.json"
            raw.parent.mkdir()
            raw.write_bytes(b"original")
            from pilot_gate import file_hash

            atomic(
                folder / "result.json",
                {
                    "job_id": JOB,
                    "tested_revision": TESTED,
                    "complete": True,
                    "verified_rank_updates": 3,
                    "tested_components": {"sampler": "old"},
                    "original_receipt_sha256": file_hash(raw),
                    "launcher_sha256": SCRIPT,
                    "trainer": {},
                },
            )
            with (
                patch("smoke_binding.fingerprint", return_value={"sampler": "new"}),
                self.assertRaisesRegex(ValueError, "tested runtime"),
            ):
                verify(folder, folder)

    def test_proven_early_launcher_error_can_retry_but_ambiguous_submission_waits(self):
        with tempfile.TemporaryDirectory() as temp:
            driver = Driver(SimpleNamespace(campaign=Path(temp), role="clariden"))
            key, tag = "assemble", "opb-early-failure"
            f = driver.control / "submissions" / tag
            f.mkdir(parents=True)
            intent = {"tag": tag, "name": "opb70b-match", "time": 1}
            atomic(f / "intent.json", intent)
            driver.intents[key] = intent
            atomic(
                f / "launcher-error.json",
                {"error": "staging preflight failed", "returncode": 2, "time": 1, "reaped": True},
            )
            self.assertIn("pre-submit failure", driver.reconcile(key))
            self.assertNotIn(key, driver.intents)
            with patch.object(driver, "active", return_value=["other"]):
                self.assertIn("active job", driver.submit(key, "opb70b-match", ["sbatch"], {}))
            driver.intents[key] = intent
            atomic(
                f / "sbatch-argv.json", {"tag": tag, "argv": ["/bin/sbatch", "--comment=" + tag]}
            )
            with patch("control.command", return_value=""):
                self.assertIn("unconfirmed", driver.reconcile(key))
            self.assertIn(key, driver.intents)
