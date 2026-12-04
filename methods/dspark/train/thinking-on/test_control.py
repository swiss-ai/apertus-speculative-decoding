import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from control import Driver


class ControlTest(unittest.TestCase):
    def test_recovers_accepted_job_after_interrupted_submit(self):
        with tempfile.TemporaryDirectory() as temp:
            driver = Driver(SimpleNamespace(campaign=Path(temp), role="clariden"))
            driver.intents["assemble"] = {"time": 1}

            def respond(argv, env=None):
                if argv[0] == "squeue":
                    return ""
                if "--name" in argv:
                    return "123|opb70b-match\n"
                if argv[0] == "sacct":
                    return "RUNNING\n"
                self.fail("duplicate submission")

            with patch("control.command", respond):
                self.assertEqual(
                    driver.submit("assemble", "opb70b-match", ["sbatch"], {}),
                    "waiting for accounting 123",
                )
            self.assertEqual(driver.history["assemble"][0]["id"], "123")

    def test_unfinished_beverin_assembly_does_no_remote_work(self):
        with tempfile.TemporaryDirectory() as temp:
            driver = Driver(SimpleNamespace(campaign=Path(temp), role="beverin"))
            with patch("control.command", side_effect=AssertionError("premature job")):
                self.assertIn("waiting", driver.beverin())
