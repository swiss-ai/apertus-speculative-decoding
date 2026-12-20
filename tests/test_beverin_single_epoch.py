"""CPU checks for one-epoch completion, validation recovery and continuation audits."""
import hashlib
import json
import logging
import os
from contextlib import suppress
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "methods/dspark/beverin"))
from audit_train import audit
from multi_epoch import install as install_multi_epoch
from single_epoch import check_validation_input, install, read_completion, validated_artifacts


def checkpoint(root, step=4, local=0):
    folder = root / "0"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "optimizer_state_dict.pt", "scheduler_state_dict.pt", "config.json"):
        (folder / name).write_text("preserved-" + name)
    (folder / "training_state.json").write_text(json.dumps(
        {"epoch": 0, "local_step": local, "global_step": step}))
    (folder / "verified-finite.json").write_text(json.dumps(
        {"finite": True, "global_step": step, "epoch": 0, "local_step": local}))


def trainer_type(*, ring=False):
    class StubCheckpointer(SimpleNamespace):
        def update_best_symlink(self, epoch):
            (self.path / "checkpoint_best").symlink_to(str(epoch), target_is_directory=True)

    class StubTrainer:
        def __init__(self, root, fail_val=False, interrupted=False):
            self.checkpointer = StubCheckpointer(path=root,
                previous_epoch=0 if (root / "0/training_state.json").exists() else -1)
            self.resume_from_checkpoint = self.checkpointer.previous_epoch == 0
            self.config = SimpleNamespace(num_epochs=1, max_steps=None)
            self.train_loader, self.val_loader = list(range(4)), [1, 2]
            self.rank, self.is_distributed = 0, False
            self.calls, self.trained_steps = [], 0
            self.fail_val, self.interrupted = fail_val, interrupted
            self.setup_trainer()

        def setup_trainer(self):
            state = self._load_training_state()
            self.global_step = state.get("global_step", 0)
            self.current_epoch = 0 if not state or state["local_step"] else 1
            self.best_val_loss = float("inf")
            candidate = self.checkpointer.path / "checkpoint_best/val_metrics.json"
            if candidate.is_file():
                with suppress(ValueError, TypeError, KeyError):
                    self.best_val_loss = float(json.loads(candidate.read_text())["loss_epoch"])

        def _load_training_state(self):
            p = self.checkpointer.path / "0/training_state.json"
            return json.loads(p.read_text()) if p.exists() else {}

        def train_epoch(self, epoch):
            self.calls.append("train")
            self.trained_steps += 4 - self.global_step
            self.global_step = 4

        def maybe_save_checkpoint(self, epoch, local_step=0):
            self.calls.append("save")
            checkpoint(self.checkpointer.path, self.global_step, local_step)

        def val_epoch(self, epoch):
            self.calls.append("val")
            if self.fail_val:
                raise RuntimeError("validation failed")
            return {"loss_epoch": .5, "eal_epoch": 2.5}

        def run_training(self):
            if self.interrupted:
                return  # graceful_shutdown can swallow TrainingInterruptedError
            for epoch in range(self.current_epoch, self.config.num_epochs):
                self.train_epoch(epoch)
                self.maybe_save_checkpoint(epoch)
                result = self.val_epoch(epoch)
                if result["loss_epoch"] < self.best_val_loss:
                    (self.checkpointer.path / "0/val_metrics.json").write_text(json.dumps(result))

    if ring:
        # Production installs the ring's multi-epoch hooks before the one-epoch guard.
        install_multi_epoch(StubTrainer, StubCheckpointer, log=lambda line: None)
    install(StubTrainer, lambda self: None, logging.getLogger("single-epoch-test"))
    return StubTrainer


class SingleEpochTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "checkpoints"
        self.root.mkdir()
        self.environment = patch.dict(os.environ, {
            "BEVERIN_SINGLE_EPOCH": "1", "BEVERIN_EXPECTED_EPOCH_STEPS": "4",
            "BEVERIN_SEGMENT_STEPS": "0", "BEVERIN_PILOT_RESUME": "0",
            "BEVERIN_PROFILE_STEPS": "0",
        })
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.temp.cleanup()

    def test_fresh_one_epoch(self):
        trainer = trainer_type()(self.root)
        trainer.run_training()
        self.assertEqual(trainer.calls, ["train", "save", "val"])
        self.assertEqual(trainer.trained_steps, 4)
        self.assertEqual(read_completion(self.root, 4)["global_step"], 4)

    def test_mid_epoch_resume_trains_only_remaining_steps(self):
        checkpoint(self.root, 2, 2)
        trainer = trainer_type()(self.root)
        trainer.run_training()
        self.assertEqual(trainer.trained_steps, 2)
        self.assertIsNotNone(read_completion(self.root, 4))

    @patch.dict(os.environ, {"BEVERIN_VALIDATION_SCAN": "scan.json"})
    def test_explicit_validation_only_fails_before_any_training(self):
        trainer = trainer_type(ring=True)
        for state in (None, (2, 2), (4, 4), (3, 0)):
            with self.subTest(state=state):
                if state is not None:
                    checkpoint(self.root, *state)
                retry = trainer(self.root)
                with self.assertRaisesRegex(ValueError, "validation-only"):
                    retry.run_training()
                self.assertEqual(retry.calls, [])
        checkpoint(self.root)
        for key, value in (("resume_from_checkpoint", False), ("global_step", 0)):
            retry = trainer(self.root)
            setattr(retry, key, value)
            with self.assertRaisesRegex(ValueError, "validation-only"):
                retry.run_training()
            self.assertEqual(retry.calls, [])
        accepted = trainer(self.root)
        accepted.run_training()
        self.assertEqual(accepted.calls, ["val"])
        self.assertEqual(accepted.trained_steps, 0)
        self.assertIsNotNone(read_completion(self.root, 4))

    def test_validation_scan_rejects_wrong_or_modified_checkpoint(self):
        checkpoint(self.root)
        head = self.root / "0"
        marker = head / "verified-finite.json"
        artifacts = [f for f in head.iterdir() if f != marker]
        finite = json.loads(marker.read_text())
        finite["files"] = {f.name: f.stat().st_size for f in artifacts}
        marker.write_text(json.dumps(finite))
        record = {
            "finite": True, "verified_finite_marker": finite, "checkpoint": str(head),
            "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in artifacts},
        }
        scan = self.root / "scan.json"
        scan.write_text(json.dumps(record))
        check_validation_input(self.root, 4, scan)
        with self.assertRaises(ValueError):
            check_validation_input(self.root, 3, scan)
        for name in ("model.safetensors", "optimizer_state_dict.pt", "scheduler_state_dict.pt"):
            prior = (head / name).read_bytes()
            (head / name).write_bytes(b"x" * len(prior))
            check_validation_input(self.root, 4, scan, metadata_only=True)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                check_validation_input(self.root, 4, scan)
            (head / name).write_bytes(prior)
        for bad in ({"finite": False}, {"verified_finite_marker": {}},
                    {"checkpoint": "other"}, {"sha256": {}}):
            scan.write_text(json.dumps({**record, **bad}))
            with self.assertRaises(ValueError):
                check_validation_input(self.root, 4, scan, metadata_only=True)
        scan.write_text(json.dumps(record))
        (self.root / "numerical-failure.json").write_text("{}")
        with self.assertRaises(ValueError):
            check_validation_input(self.root, 4, scan)
        self.assertIsNone(read_completion(self.root, 4))

    def test_final_checkpoint_resumes_only_validation(self):
        checkpoint(self.root)
        before = (self.root / "0/model.safetensors").read_bytes()
        trainer = trainer_type()(self.root)
        trainer.run_training()
        self.assertEqual(trainer.calls, ["val"])
        self.assertEqual(trainer.trained_steps, 0)
        self.assertEqual((self.root / "0/model.safetensors").read_bytes(), before)
        self.assertIsNotNone(read_completion(self.root, 4))

    def test_validated_continuation_is_noop_and_does_not_overwrite(self):
        trainer_type()(self.root).run_training()
        marker = (self.root / "single-epoch-complete.json").read_bytes()
        trainer = trainer_type()(self.root)
        trainer.run_training()
        self.assertEqual(trainer.calls, [])
        self.assertEqual((self.root / "single-epoch-complete.json").read_bytes(), marker)

    def test_validation_failure_stays_incomplete_and_can_retry(self):
        trainer = trainer_type()(self.root, fail_val=True)
        with self.assertRaises(RuntimeError):
            trainer.run_training()
        self.assertIsNone(read_completion(self.root, 4))
        retry = trainer_type()(self.root)
        retry.run_training()
        self.assertEqual(retry.calls, ["val"])
        self.assertIsNotNone(read_completion(self.root, 4))

    def test_swallowed_interruption_does_not_mark_complete(self):
        trainer_type()(self.root, interrupted=True).run_training()
        self.assertIsNone(read_completion(self.root, 4))

    def test_archived_checkpoint_retries_validation_exactly_once(self):
        trainer = trainer_type(ring=True)
        with self.assertRaisesRegex(RuntimeError, "validation failed"):
            trainer(self.root, fail_val=True).run_training()
        archive = self.root / "epochs/epoch-0"
        self.assertTrue((archive / "training_state.json").is_file())
        self.assertFalse((archive / "val_metrics.json").exists())
        self.assertIsNone(read_completion(self.root, 4))
        retry = trainer(self.root)
        self.assertEqual(retry._beverin_pending_val, 0)
        retry.run_training()
        self.assertEqual(retry.calls, ["val"])
        self.assertEqual(retry.trained_steps, 0)
        metrics = read_completion(self.root, 4)["validation"]
        self.assertEqual(json.loads((archive / "val_metrics.json").read_text()), metrics)
        self.assertTrue((archive / "model.safetensors").samefile(self.root / "0/model.safetensors"))

    def test_torn_candidate_metrics_revalidate_but_marker_fails_closed(self):
        checkpoint(self.root)
        (self.root / "0/val_metrics.json").write_text("{")
        self.assertIsNone(validated_artifacts(self.root, 4))
        retry = trainer_type()(self.root)
        retry.run_training()
        self.assertEqual(retry.calls, ["val"])
        (self.root / "0/val_metrics.json").write_text("{")
        with self.assertRaises(ValueError):
            read_completion(self.root, 4)

    def test_unmarked_invalid_metrics_cannot_block_a_worse_but_valid_retry(self):
        checkpoint(self.root)
        (self.root / "checkpoint_best").symlink_to("0", target_is_directory=True)
        path = self.root / "0/val_metrics.json"
        path.write_text('{"loss_epoch": 0.25, "eal_epoch": null}')
        trainer = trainer_type()(self.root)
        self.assertEqual(trainer.best_val_loss, 0.25)
        trainer.run_training()
        self.assertEqual(trainer.calls, ["val"])
        self.assertEqual(read_completion(self.root, 4)["validation"]["loss_epoch"], 0.5)
        path.write_text('{"loss_epoch": 0.25, "eal_epoch": null}')
        changed = trainer_type()(self.root)
        with self.assertRaisesRegex(ValueError, "Completion marker does not match"):
            changed.run_training()
        self.assertEqual(changed.calls, [])

    def test_invalid_epoch_or_pilot_contract_rejected(self):
        trainer = trainer_type()(self.root)
        trainer.config.num_epochs = 10
        with self.assertRaises(ValueError):
            trainer.run_training()
        trainer.config.num_epochs = 1
        with patch.dict(os.environ, {"BEVERIN_SEGMENT_STEPS": "100"}):
            with self.assertRaises(ValueError):
                trainer.run_training()
        self.assertEqual(trainer.calls, [])

    def test_audit_allows_only_authenticated_no_progress_paths(self):
        work = Path(self.temp.name) / "work"
        run = work / "runs/run"
        (run / "deployments/1").mkdir(parents=True)
        (run / "logs").mkdir()
        checkpoints = run / "checkpoints"
        checkpoint(checkpoints)
        self.assertEqual(audit(work, "run", "1", "start"), 0)
        self.assertEqual(audit(work, "run", "1", "finish", completion_skip=True), 1)
        trainer_type()(checkpoints).run_training()
        self.assertEqual(audit(work, "run", "1", "finish", completion_skip=True), 0)
        self.assertEqual(audit(work, "run", "1", "finish"), 1)
        (run / "logs/train-1-node0.log").write_text(
            "Resuming training on epoch 1.\nBEVERIN_VALIDATION_ONLY: resumed validation\n")
        self.assertEqual(audit(work, "run", "1", "finish"), 0)


if __name__ == "__main__":
    unittest.main()
