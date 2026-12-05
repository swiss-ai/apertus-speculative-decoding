import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from handoff_control import beverin
from overflow_trial import BATCH, PILOT, RUNTIME, WORKER_SECONDS, assess, capacity, decide
from teacher_cohorts import load, publish


def rates():
    def platform(seconds, overhead):
        return {
            "pilot": {
                "conversations": 192,
                "completion_tokens": 500000,
                "generation_seconds_this_attempt": seconds,
                "wall": {"seconds": seconds + overhead},
            },
            "full_shards": [],
        }

    return {"clariden": platform(320, 1100), "beverin": platform(625, 900)}


class OverflowTest(unittest.TestCase):
    def test_favorable_identical_source_vetoes_late_allocation_short_backlog_or_stale_view(self):
        now = 20000
        source = {"unix": now, "eligible": list(range(256))}
        obs = rates()

        def result(s, start=now, wall=WORKER_SECONDS):
            return assess(1358781, obs, s, start, wall, now)

        decision = result(source)
        self.assertTrue(decision["approved"])
        self.assertEqual(decision["source_parallel_nodes_assumed_immediately"], 8)
        self.assertLess(
            decision["projected_worker_finish_unix"], decision["projected_source_finish_unix"]
        )
        self.assertFalse(result(source, start=decision["projected_source_finish_unix"])["approved"])
        self.assertFalse(result(source, wall=3600)["approved"])
        self.assertFalse(result(dict(source, eligible=[1, 2]))["approved"])
        self.assertFalse(result(dict(source, unix=now - 121))["approved"])
        obs["clariden"]["full_shards"] = [
            {"conversations": 5308, "generation_seconds_this_attempt": 530.8}
        ]
        changed = result(source)
        self.assertEqual(changed["rates"]["clariden"]["rate_basis"], "full_shards")
        self.assertAlmostEqual(changed["rates"]["clariden"]["conversations_per_node_second"], 10)

    def test_two_positive_decisions_are_required_before_selecting_one_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            out = data / "teacher-handoff/decisions" / BATCH
            now = int(time.time())
            source = {"unix": now, "eligible": list(range(256))}
            publish(out / "clariden-latest.json", source)
            admit = data / "teacher-handoff/admissions" / (RUNTIME + ".json")
            publish(admit, {"revision": RUNTIME, "job": PILOT})
            publish(
                data / "teacher-handoff/pilots" / PILOT / "paired-platform.json",
                {"source": "paired"},
            )
            dry = {"phase": "reservation", "start": now, "available_seconds": WORKER_SECONDS}
            real = dict(dry, phase="live", job="123")
            with (
                patch("overflow_trial.verify_admission_links"),
                patch("overflow_trial.observations", return_value=(1358781, rates())),
                patch(
                    "overflow_trial.capacity",
                    side_effect=[dry, dict(real, available_seconds=60), real],
                ),
                patch("overflow_trial.declare_plan") as declaration,
            ):
                self.assertIn("unassigned", decide(data, out, admit))
                reservation = data / "teacher-handoff/batches" / BATCH / "reservation.json"
                self.assertEqual(load(reservation)["pilot_job"], PILOT)
                declaration.assert_not_called()
                driver = SimpleNamespace(
                    data=data,
                    scripts=data,
                    history={},
                    intents={},
                    submit=lambda key, name, argv, env: env["PILOT_DEPENDENCY"],
                )
                with patch("handoff_control.verify_admission_links"):
                    self.assertEqual(beverin(driver), "")
                self.assertIn("exceeds", decide(data, out, admit))
                declaration.assert_not_called()
                self.assertIn("declared one worker", decide(data, out, admit))
                declaration.assert_called_once_with(
                    data, BATCH, admit, source["eligible"], 1, attempt_limit=1
                )
                self.assertEqual(len(list(out.glob("live-*.json"))), 1)

    def test_queued_job_or_wrong_live_tag_cannot_activate(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            key = "teacher-worker:" + BATCH + ":0"
            publish(
                data / "control/beverin.json",
                {"history": {key: [{"id": "123", "tag": "unique"}]}, "intents": {}},
            )
            sched = {
                "JobId": "123",
                "Comment": "unique",
                "JobName": "opb70-amd-" + BATCH + "-0",
                "Partition": "mi300",
                "Account": "infra01",
                "NumNodes": "1",
                "JobState": "PENDING",
            }
            with patch("overflow_trial.info", return_value=sched):
                self.assertIsNone(capacity(data))
            with (
                patch(
                    "overflow_trial.info",
                    return_value=dict(sched, Comment="other", JobState="RUNNING"),
                ),
                self.assertRaisesRegex(ValueError, "exact campaign"),
            ):
                capacity(data)
