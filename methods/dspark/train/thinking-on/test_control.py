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

    def test_unfinished_beverin_assembly_does_no_remote_work(self):
        with tempfile.TemporaryDirectory() as temp:
            driver = Driver(SimpleNamespace(campaign=Path(temp), role="beverin"))
            with patch("control.command", side_effect=AssertionError("premature job")):
                self.assertIn("waiting", driver.beverin())
