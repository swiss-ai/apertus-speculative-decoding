import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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

    def test_unrelated_user_admin_and_zero_priority_holds_are_never_renamed(self):
        claim = {"part": 17, "batch": "b0", "slot_number": 0}
        with tempfile.TemporaryDirectory() as tmp:
            for reason, raw in (
                ("JobHeldUser", ARRAY),
                ("JobHeldAdmin", "51122"),
                ("Priority", "51122"),
            ):
                sched = FakeSlurm()
                sched.reason, sched.raw = reason, raw
                with self.subTest(reason=reason, raw=raw):

                    def existing_hold(argv, scheduler=sched):
                        return scheduler(argv).replace("Priority=123", "Priority=0")

                    self.assertIsNone(hold_one(Path(tmp), claim, existing_hold))
                    self.assertFalse(
                        any(a[1] in ("update", "hold", "release") for a in sched.calls)
                    )

    def test_stop_fences_ungranted_claim_and_recovers_hold_without_mutating_array(self):
        from handoff_control import clariden
        from teacher_lease import recover_hold

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            root = data / "teacher-handoff"
            plan = root / "batches/t/plan.json"
            publish(plan, {"batch": "t", "workers": 1})
            slot = "teacher-worker:t:0"
            claim = {"slot": slot, "part": 17, "batch": "t", "slot_number": 0}
            publish(root / "claims/part-017.json", claim)
            (root / "STOP").touch()
            scheduler = FakeSlurm()
            hold_one(data, claim, scheduler)  # host interrupts before a hold receipt or grant
            scheduler.calls = []
            with (
                patch("handoff_control.verify_plan", return_value=load(plan)),
                patch(
                    "handoff_control.recover_hold", side_effect=lambda c: recover_hold(c, scheduler)
                ),
                patch(
                    "handoff_control.release_one", side_effect=lambda h: release_one(h, scheduler)
                ),
            ):
                self.assertIn("released", clariden(SimpleNamespace(data=data)))
            self.assertTrue((plan.parent / "0/fenced.json").exists())
            self.assertFalse((root / "grants").exists())
            self.assertEqual(
                [a for a in scheduler.calls if a[1] in ("update", "hold", "release")],
                [["scontrol", "release", "51122"]],
            )

    def test_stop_reconciles_inflight_publication_only_after_verified_termination(self):
        from handoff_control import beverin, clariden

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            root = data / "teacher-handoff"
            slot = "teacher-worker:t:0"
            plan = root / "batches/t/plan.json"
            publish(plan, {"batch": "t", "workers": 1, "concurrency": 1, "runtime_revision": "rev"})
            claim = {"part": 17, "slot": slot, "batch": "t", "slot_number": 0}
            publish(root / "claims/part-017.json", claim)
            sched = FakeSlurm()
            held = hold_one(data, claim, sched)
            publish(root / "holds/part-017.json", held)
            publish(root / "grants/71.json", dict(claim, job="71"))
            ready = data / "parts/part-017/READY.json"
            publish(ready, {"rows": 5})
            publish(root / "published/part-017.json", {"ready_sha256": file_hash(ready)})
            (root / "STOP").touch()
            drv = SimpleNamespace(
                data=data, history={slot: [{"id": "71"}]}, finished=lambda _: None
            )
            with (
                patch("handoff_control.verify_plan", return_value=load(plan)),
                patch("handoff_control.release_one", side_effect=lambda h: release_one(h, sched)),
            ):
                self.assertIsNone(beverin(drv))
                self.assertIsNone(clariden(drv))
                self.assertEqual(sched.reason, "JobHeldUser")
                drv.finished = lambda _: ["COMPLETED"]
                self.assertIsNone(beverin(drv))
                self.assertTrue((plan.parent / "0/complete.json").exists())
                self.assertIn("released", clariden(drv))
            self.assertEqual(load(root / "returned/part-017.json")["disposition"], "sealed")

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
            attempt = private / "attempt-71-1.jsonl"
            attempt.write_bytes(b"attempt\n")
            launch = private / "launch-71"
            launch.mkdir()
            (launch / "runtime-sha256.txt").write_text("f" * 64 + "  /model/weights.safetensors\n")
            admit = {
                "fingerprint": {"image_sha256": "image"},
                "weight_files": {"weights.safetensors": "f" * 64},
            }
            from control import Driver
            from teacher_cohorts import PRIMARY

            for field, pin in (
                ("paired_analysis_sha256", hand / "pilots/90/paired-platform.json"),
                ("pilot_complete_sha256", root / "pilots-beverin/rev/PILOT_COMPLETE.json"),
                ("ready_sha256", root / "pilots-beverin/rev/READY.json"),
                ("clariden_ready_sha256", root / "pilots" / PRIMARY / "READY.json"),
                ("dataset_sha256", root / "source/prompts/SHA256SUMS"),
            ):
                publish(pin, {"field": field})
                admit[field] = file_hash(pin)
            admit.update(revision="rev", job="90")
            admission = hand / "admissions/rev.json"
            hold = hand / "holds/part-017.json"
            publish(admission, admit)
            publish(hold, {"part": 17})
            grant.update(admission_sha256=file_hash(admission), source_hold_sha256=file_hash(hold))
            publish(hand / "grants/71.json", grant)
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
            driver = Driver(
                SimpleNamespace(
                    campaign=root,
                    role="clariden",
                    pilot="4107741",
                    generation=root / "code" / PRIMARY,
                )
            )
            damage = driver.control / "damaged-output.json"
            (dest / "READY.json").unlink()
            (dest / attempt.name).unlink()
            (dest / attempt.name).write_text("substituted canonical")
            publish(damage, {"part": "part-017", "job": "81"})
            self.assertEqual(driver.recover_published(damage), ({17}, set()))
            self.assertTrue((dest / "READY.json").samefile(private / "READY.json"))
            self.assertTrue((dest / attempt.name).samefile(attempt))
            self.assertEqual(
                len(list((root / "recovery/part-017-beverin").glob("canonical-*/attempt*"))), 1
            )
            self.assertFalse(damage.exists())
            attempt.write_bytes(b"changed\n")
            with self.assertRaisesRegex(ValueError, "attempt bytes"):
                publish_part(root, grant, admit, private, dest)

            publish(damage, {"part": "part-017", "job": "82"})
            for ix in range(256):
                f = root / "parts" / f"part-{ix:03d}" / "READY.json"
                if not f.exists():
                    publish(f, {})
            driver._pilot_verified = True
            with (
                patch.object(driver, "active", return_value=[]),
                patch.object(
                    driver, "submit", side_effect=AssertionError("impossible GH200 retry")
                ),
            ):
                self.assertIn("require verified recovery", driver.native())
            self.assertTrue(damage.exists())
            self.assertTrue((driver.control / "repair-needed/part-017.json").exists())
            self.assertEqual((dest / attempt.name).read_bytes(), b"changed\n")

    def test_only_real_capacity_and_reviewed_plan_can_withdraw_one_source_task(self):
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
