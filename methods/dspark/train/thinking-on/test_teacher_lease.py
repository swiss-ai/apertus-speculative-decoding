import tempfile
import time
import unittest
from pathlib import Path

from teacher_cohorts import file_hash, load, publish
from teacher_lease import ARRAY, TAG, hold_one, live_worker, release_one, reserve_standby
from teacher_worker import publish_part


class FakeSlurm:
    def __init__(self, split=True, starts=False):
        self.raw = ARRAY
        self.split, self.starts = split, starts
        self.name = "opb70b-on-parts"
        self.state = "PENDING"
        self.reason = "Priority"
        self.calls = []

    def __call__(self, argv):
        self.calls.append(argv)
        if argv[0] == "squeue":
            return f"{ARRAY}|17|{self.state}|{TAG}|{self.name}\n"
        if argv[1] == "update":
            self.name = argv[-1][5:]
            if self.split:
                self.raw = "51122"
            if self.starts:
                self.state = "RUNNING"
            return ""
        if argv[1] in ("hold", "release"):
            if argv[-1] != self.raw or self.raw == ARRAY:
                raise AssertionError("whole-array mutation")
            self.reason = "JobHeldUser" if argv[1] == "hold" else "Priority"
            return ""
        return (
            f"JobId={self.raw} ArrayJobId={ARRAY} ArrayTaskId=17 "
            f"Account=infra01 JobName={self.name} Comment={TAG} "
            f"JobState={self.state} Reason={self.reason} "
            f"Priority={0 if self.reason == 'JobHeldUser' else 123}"
        )


class LeaseTest(unittest.TestCase):
    def test_split_and_hold_only_exact_individual_before_worker_grant(self):
        claim = {"part": 17, "batch": "b0", "slot_number": 0}
        with tempfile.TemporaryDirectory() as temp:
            run = FakeSlurm()
            root = Path(temp)
            held = hold_one(root, claim, run)
            self.assertEqual(held["numeric_id"], "51122")
            self.assertIn(["scontrol", "hold", "51122"], run.calls)
            self.assertEqual(hold_one(root, claim, run), held)
            release_one(held, run)
            self.assertIn(["scontrol", "release", "51122"], run.calls)
            with self.assertRaisesRegex(ValueError, "whole array"):
                release_one(dict(held, numeric_id=ARRAY), run)
            self.assertFalse(any(a[0] == "scancel" for a in run.calls))

    def test_unsplit_active_or_started_parts_are_never_held(self):
        claim = {"part": 17, "batch": "b0", "slot_number": 0}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            unsplit = FakeSlurm(split=False)
            with self.assertRaisesRegex(ValueError, "unique element"):
                hold_one(root, claim, unsplit)
            self.assertFalse(any(x[1] == "hold" for x in unsplit.calls))
            started = FakeSlurm(starts=True)
            self.assertIsNone(hold_one(root, claim, started))
            self.assertFalse(any(x[1] == "hold" for x in started.calls))
            part = root / "parts/part-017"
            part.mkdir(parents=True)
            (part / "attempt-1.jsonl").touch()
            self.assertIsNone(hold_one(root, claim, FakeSlurm()))

    def test_worker_must_be_live_and_match_owned_beverin_job_and_tag(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            now = int(time.time())
            worker = {
                "cluster": "beverin",
                "job": "77",
                "slot": "slot1",
                "slurm_tag": "unique77",
                "heartbeat": now,
            }
            publish(
                root / "control/beverin.json",
                {"history": {"slot1": [{"id": "77", "tag": "unique77"}]}},
            )
            self.assertTrue(live_worker(root, worker, now))
            self.assertFalse(live_worker(root, dict(worker, job="78"), now))
            self.assertFalse(live_worker(root, dict(worker, slurm_tag="wrong"), now))
            self.assertFalse(live_worker(root, worker, now + 180))

    def test_conditional_reservation_has_no_shard_assignment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reservation = reserve_standby(root, "probe", "777882", "a" * 40)
            self.assertEqual(set(load(reservation)), {"batch", "runtime_revision", "pilot_job"})
            self.assertFalse((root / "teacher-handoff/claims").exists())
            self.assertFalse((reservation.parent / "plan.json").exists())

    def test_publish_private_amd_output_atomically_after_validating_grants(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hand = root / "teacher-handoff"
            dest = root / "parts/part-017"
            private = hand / "outputs/rev/part-017"
            private.mkdir(parents=True)
            dest.mkdir(parents=True)
            src = root / "source/prompts/parts/part-017.jsonl"
            src.parent.mkdir(parents=True)
            src.write_text("source")
            grant = {
                "part": 17,
                "slot": "abc:0",
                "batch": "abc",
                "job": "71",
                "runtime_revision": "rev",
                "admission_sha256": "approval",
                "source_hold_sha256": "hold",
            }
            publish(hand / "grants/71.json", grant)
            attempt = private / "attempt-71-1.jsonl"
            attempt.write_bytes(b"attempt\n")
            launch = private / "launch-71"
            launch.mkdir()
            (launch / "runtime-sha256.txt").write_text("f" * 64 + "  /model/weights.safetensors\n")
            admit = {
                "fingerprint": {"image_sha256": "image"},
                "weight_files": {"weights.safetensors": "f" * 64},
            }
            ready = {
                "job": "71",
                "image_sha256": "image",
                "limit": None,
                "source_sha256": file_hash(src),
                "expected_turns": 1,
                "accounted_turns": 1,
                "attempts": {
                    attempt.name: {"bytes": attempt.stat().st_size, "sha256": file_hash(attempt)}
                },
            }
            publish(private / "READY.json", ready)
            stale = dest / "attempt-other.jsonl"
            stale.touch()
            with self.assertRaisesRegex(ValueError, "another producer"):
                publish_part(root, grant, admit, private, dest)
            stale.unlink()
            publish_part(root, grant, admit, private, dest)
            publish_part(root, grant, admit, private, dest)
            self.assertTrue((dest / attempt.name).samefile(attempt))
            self.assertTrue((dest / "READY.json").samefile(private / "READY.json"))
            self.assertEqual(
                load(hand / "published/part-017.json")["ready_sha256"],
                file_hash(dest / "READY.json"),
            )
            attempt.write_bytes(b"changed\n")
            with self.assertRaisesRegex(ValueError, "attempt bytes"):
                publish_part(root, grant, admit, private, dest)

    def test_only_real_capacity_and_reviewed_plan_can_withdraw_one_source_task(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from handoff_control import clariden
        from teacher_cohorts import PRIMARY
        from teacher_lease import declare_plan

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            root = data / "teacher-handoff"
            rev = "a" * 40
            jid = "777882"
            pins = {}
            for name, path in (
                ("paired_analysis_sha256", root / "pilots" / jid / "paired-platform.json"),
                ("pilot_complete_sha256", data / "pilots-beverin" / rev / "PILOT_COMPLETE.json"),
                ("ready_sha256", data / "pilots-beverin" / rev / "READY.json"),
                ("clariden_ready_sha256", data / "pilots" / PRIMARY / "READY.json"),
                ("dataset_sha256", data / "source/prompts/SHA256SUMS"),
            ):
                publish(path, {"sample": name})
                pins[name] = file_hash(path)
            approval = root / "admissions" / (rev + ".json")
            publish(approval, dict(pins, job=jid, revision=rev))
            plan = declare_plan(data, "first", approval, [17], 1)
            user = SimpleNamespace(data=data)
            self.assertIsNone(clariden(user))
            self.assertFalse((root / "claims").exists())
            worker = {
                "slot": "teacher-worker:first:0",
                "job": "71",
                "slurm_tag": "t",
                "plan_sha256": file_hash(plan),
                "cluster": "beverin",
                "heartbeat": int(time.time()),
            }
            publish(root / "workers/71.json", worker)
            publish(
                data / "control/beverin.json",
                {"history": {worker["slot"]: [{"id": "71", "tag": "t"}]}},
            )
            scheduler = FakeSlurm()
            with (
                patch("handoff_control.pending_indices", return_value={17}),
                patch(
                    "handoff_control.hold_one", side_effect=lambda d, c: hold_one(d, c, scheduler)
                ),
            ):
                self.assertIn("granted", clariden(user))
                self.assertIsNone(clariden(user))
            grant = load(root / "grants/71.json")
            self.assertEqual(grant["source_hold_sha256"], file_hash(root / "holds/part-017.json"))
            self.assertEqual(grant["part"], 17)
            publish(plan.parent / "0/abort.json", {"job": "71", "slurm_states": ["FAILED"]})
            with patch(
                "handoff_control.release_one", side_effect=lambda held: release_one(held, scheduler)
            ):
                self.assertIn("released", clariden(user))
            self.assertEqual(load(root / "returned/part-017.json")["disposition"], "untouched")
            aggregate = root / "pilots" / jid / "paired-platform.json"
            aggregate.write_text("changed")
            with self.assertRaisesRegex(ValueError, "differs from production admission"):
                clariden(user)
