import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from handoff_control import beverin, clariden
from overflow_trial import BATCH, PILOT, RUNTIME, WORKER_SECONDS, assess, capacity, decide
from teacher_cohorts import file_hash, load, publish
from teacher_lease import decision_binding, live_budget_error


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
            real = dict(dry, phase="live", job="123", tag="owned")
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
                    data,
                    BATCH,
                    admit,
                    source["eligible"],
                    1,
                    attempt_limit=1,
                    live_decision=next(out.glob("live-*.json")),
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
            with (
                patch("overflow_trial.ended_worker", return_value=None),
                patch("overflow_trial.info", return_value=sched),
            ):
                self.assertIsNone(capacity(data))
            with (
                patch("overflow_trial.ended_worker", return_value=None),
                patch(
                    "overflow_trial.info",
                    return_value=dict(sched, Comment="other", JobState="RUNNING"),
                ),
                self.assertRaisesRegex(ValueError, "exact campaign"),
            ):
                capacity(data)

    def test_stale_held_readout_cannot_grant_after_restart_or_worker_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            root = data / "teacher-handoff"
            out = root / "decisions" / BATCH
            evidence = out / "live-100.json"
            publish(
                evidence,
                {
                    "approved": True,
                    "captured_unix": 100,
                    "source_queue": {"unix": 95},
                    "destination_queue": {
                        "phase": "live",
                        "start": 100,
                        "available_seconds": 400,
                        "job": "71",
                        "tag": "owned",
                    },
                    "rates": {"beverin": {"full_shard_seconds_including_overhead": 100}},
                    "projected_source_finish_unix": 230,
                    "latest_safe_start_unix": 130,
                    "admission_sha256": "signed",
                },
            )
            binding = decision_binding(data, BATCH, evidence)
            plan = {
                "batch": BATCH,
                "workers": 1,
                "concurrency": 1,
                "attempt_limit": 1,
                "eligible_parts": [17],
                "live_trial": binding,
                "admission_sha256": "signed",
                "runtime_revision": RUNTIME,
            }
            pp = root / "batches" / BATCH / "plan.json"
            publish(pp, plan)
            slot = "teacher-worker:" + BATCH + ":0"
            worker = {"job": "71", "slurm_tag": "owned", "slot": slot, "plan_sha256": file_hash(pp)}
            self.assertIsNone(live_budget_error(data, plan, worker, 100))
            self.assertTrue(live_budget_error(data, plan, dict(worker, slurm_tag="other"), 100))
            self.assertTrue(live_budget_error(data, plan, worker, 131))
            publish(root / "workers/71.json", worker)
            # A previously valid 30-second margin expires between the check before hold and grant.
            with (
                patch("handoff_control.verify_plan", return_value=plan),
                patch("handoff_control.live_worker", return_value=True),
                patch("handoff_control.pending_indices", return_value={17}),
                patch("handoff_control.hold_one", return_value={"numeric_id": "501"}),
                patch("handoff_control.time.time", side_effect=[100, 100, 105, 131]),
            ):
                self.assertIn("before grant", clariden(SimpleNamespace(data=data)))
            self.assertFalse((root / "grants/71.json").exists())
            self.assertTrue((root / "holds/part-017.json").exists())
            # Simulate host restart immediately after hold, before the fence was committed.
            (pp.parent / "0/fenced.json").unlink()
            (root / "workers/71.json").unlink()
            with (
                patch("handoff_control.verify_plan", return_value=plan),
                patch("handoff_control.time.time", return_value=132),
                patch("handoff_control.release_one") as release,
            ):
                self.assertIn("released", clariden(SimpleNamespace(data=data)))
                release.assert_called_once_with({"numeric_id": "501"})
            self.assertTrue((root / "returned/part-017.json").exists())
            self.assertFalse((root / "grants/71.json").exists())
            evidence.write_text("changed")
            self.assertTrue(live_budget_error(data, plan, worker, 100))

    def test_terminal_sole_worker_seals_no_transfer_without_live_scontrol_or_source_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            out = data / "teacher-handoff/decisions" / BATCH
            key = "teacher-worker:" + BATCH + ":0"
            publish(
                data / "control/beverin.json",
                {"history": {key: [{"id": "71", "tag": "owned"}]}, "intents": {}},
            )
            with (
                patch("overflow_trial.run", side_effect=["71|COMPLETED|owned|0:0", ""]),
                patch("overflow_trial.info", side_effect=AssertionError("purged record")),
            ):
                self.assertIn("no source transfer", decide(data, out, data / "unused"))
            self.assertEqual(load(out / "no-transfer.json")["worker"]["job"], "71")
            self.assertFalse((data / "teacher-handoff/batches" / BATCH / "plan.json").exists())
