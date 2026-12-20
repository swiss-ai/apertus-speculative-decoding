"""CPU checks for multi-epoch resume and per-epoch archives on the checkpoint ring."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "methods/dspark/beverin"))
from multi_epoch import archive_epoch, install, resume_point

STEPS = 5  # optimizer steps per epoch


def ring_save(root, epoch, local_step, global_step, weights):
    """What the ring leaves behind: the newest save in root/0, the old one renamed away."""
    zero = root / "0"
    if zero.exists():
        zero.rename(root / ("old-%d" % global_step))
    zero.mkdir(parents=True)
    (zero / "model.safetensors").write_text(weights)
    (zero / "config.json").write_text("{}")
    (zero / "training_state.json").write_text(json.dumps(
        {"epoch": epoch, "local_step": local_step, "global_step": global_step}))
    (zero / "verified-finite.json").write_text(json.dumps({"finite": True, "global_step": global_step}))


class Checkpointer:
    def __init__(self, path):
        self.path = path

    def val_metrics_path(self, epoch):
        return self.path / str(epoch) / "val_metrics.json"

    def update_best_symlink(self, epoch):
        link = self.path / "checkpoint_best"
        if link.is_symlink():
            link.unlink()
        link.symlink_to(Path(str(epoch)), target_is_directory=True)


class Trainer:
    """Speculators' resume and epoch loop, reduced to what the ring changes."""

    def __init__(self, root, num_epochs, stop_at=None, kill_in_val=None):
        self.checkpointer = Checkpointer(root)
        self.resume_from_checkpoint = True
        self.is_distributed = False
        self.val_loader = object()
        self.num_epochs, self.stop_at, self.kill_in_val = num_epochs, stop_at, kill_in_val
        self.trained = []  # (epoch, local_step)
        self.validated = []  # epochs, in order

    def setup_trainer(self):
        # Speculators: the epoch is the highest integer directory, which is always 0.
        if (self.checkpointer.path / "0").exists():
            state = json.loads((self.checkpointer.path / "0/training_state.json").read_text())
            if state["epoch"] == 0 and state["local_step"] > 0:
                self.current_epoch, self._resume_local_step = 0, state["local_step"]
            else:
                self.current_epoch, self._resume_local_step = 1, 0
            self.global_step = state["global_step"]
        else:
            self.current_epoch, self._resume_local_step, self.global_step = 0, 0, 0

    def train_epoch(self, epoch):
        skip = self._resume_local_step if epoch == self.current_epoch else 0
        self._resume_local_step = 0
        for local in range(skip + 1, STEPS + 1):
            self.global_step += 1
            self.trained.append((epoch, local))
            if self.stop_at is not None and self.global_step == self.stop_at:
                self.maybe_save_checkpoint(epoch, local_step=local)
                raise SystemExit(0)

    def maybe_save_checkpoint(self, epoch, local_step=0):
        ring_save(self.checkpointer.path, epoch, local_step, self.global_step,
                  "weights-at-%d" % self.global_step)

    def val_epoch(self, epoch):
        if epoch == self.kill_in_val:  # the link's time limit hits during validation
            raise SystemExit(0)
        self.validated.append(epoch)
        return {"loss_epoch": 1.0 / (epoch + 1), "eal_epoch": 4.0 + epoch}

    def run(self):
        self.setup_trainer()
        self.run_training()

    def run_training(self):
        for epoch in range(self.current_epoch, self.num_epochs):
            self.train_epoch(epoch)
            self.maybe_save_checkpoint(epoch)
            metrics = self.val_epoch(epoch)
            path = self.checkpointer.val_metrics_path(epoch)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(metrics))
            self.checkpointer.update_best_symlink(epoch)


class MultiEpochTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

        class T(Trainer):
            pass

        class C(Checkpointer):
            pass

        install(T, C, log=lambda line: None)
        self.T, self.C = T, C

    def tearDown(self):
        self.tmp.cleanup()

    def trainer(self, **kwargs):
        t = self.T(self.root, **kwargs)
        t.checkpointer = self.C(self.root)
        return t

    def test_resume_point(self):
        self.assertEqual(resume_point({"epoch": 2, "local_step": 3, "global_step": 13}), (2, 3, 13))
        self.assertEqual(resume_point({"epoch": 2, "local_step": 0, "global_step": 15}), (3, 0, 15))

    def test_interrupted_mid_epoch_resumes_in_the_right_epoch(self):
        first = self.trainer(num_epochs=3, stop_at=STEPS + 3)  # stops at epoch 1, step 3
        with self.assertRaises(SystemExit):
            first.run()
        second = self.trainer(num_epochs=3)
        second.run()
        steps = first.trained + second.trained
        expected = [(e, s) for e in range(3) for s in range(1, STEPS + 1)]
        self.assertEqual(steps, expected)  # every step of every epoch exactly once
        self.assertEqual(second.global_step, 3 * STEPS)

    def test_epoch_archives_and_no_stray_epoch_directories(self):
        self.trainer(num_epochs=3).run()
        for epoch in range(3):
            folder = self.root / "epochs" / ("epoch-%d" % epoch)
            self.assertEqual((folder / "model.safetensors").read_text(),
                             "weights-at-%d" % ((epoch + 1) * STEPS))
            self.assertEqual(json.loads((folder / "val_metrics.json").read_text())["eal_epoch"],
                             4.0 + epoch)
        integer_dirs = sorted(p.name for p in self.root.iterdir() if p.name.isdigit())
        self.assertEqual(integer_dirs, ["0"])
        self.assertEqual(Path(str((self.root / "checkpoint_best").readlink())), Path("0"))

    def test_validation_cut_off_by_the_time_limit_runs_on_resume(self):
        first = self.trainer(num_epochs=3, kill_in_val=1)
        with self.assertRaises(SystemExit):
            first.run()
        self.assertFalse((self.root / "epochs/epoch-1/val_metrics.json").exists())
        second = self.trainer(num_epochs=3)
        second.run()
        self.assertEqual(first.validated + second.validated, [0, 1, 2])
        self.assertEqual(second.trained[0], (2, 1))  # epoch 1 is not retrained
        self.assertEqual(json.loads(
            (self.root / "epochs/epoch-1/val_metrics.json").read_text())["eal_epoch"], 5.0)

    def test_interrupt_save_preserves_the_verified_validation_checkpoint(self):
        trainer = self.trainer(num_epochs=2, kill_in_val=0)
        with self.assertRaises(SystemExit):
            trainer.run()
        # Simulate the pinned trainer's graceful-shutdown handler, which also
        # requests an interrupt save when the signal arrived during validation.
        trainer.maybe_save_checkpoint("interrupted")
        archive = self.root / "epochs/epoch-0/model.safetensors"
        self.assertTrue((self.root / "0/model.safetensors").samefile(archive))
        retry = self.trainer(num_epochs=2)
        retry.setup_trainer()
        self.assertEqual(retry._beverin_pending_val, 0)
        retry.maybe_save_checkpoint("interrupted")
        self.assertTrue((self.root / "0/model.safetensors").samefile(archive))
        retry.run_training()
        self.assertEqual(retry.validated, [0, 1])
        self.assertEqual(retry.trained, [(1, step) for step in range(1, STEPS + 1)])

    def test_interrupt_after_more_training_still_requests_a_save(self):
        trainer = self.trainer(num_epochs=2, stop_at=STEPS + 1)
        with self.assertRaises(SystemExit):
            trainer.run()
        # A new unsaved optimizer update after the previous epoch's validation.
        trainer.global_step += 1
        trainer.maybe_save_checkpoint("interrupted")
        state = json.loads((self.root / "0/training_state.json").read_text())
        self.assertEqual(state["global_step"], STEPS + 2)

    def test_pending_validation_logs_the_stall_monitor_start_line(self):
        first = self.trainer(num_epochs=3, kill_in_val=1)
        with self.assertRaises(SystemExit):
            first.run()
        lines = []

        class T(Trainer):
            pass

        install(T, self.C, log=lines.append)
        second = T(self.root, num_epochs=3)
        second.checkpointer = self.C(self.root)
        second.run()
        self.assertIn("Validation epoch 2/3 started", lines)
        self.assertLess(lines.index("Validation epoch 2/3 started"),
                        lines.index("Validation epoch 2/3 completed"))

    def test_last_epoch_validation_cut_off_runs_on_resume(self):
        first = self.trainer(num_epochs=2, kill_in_val=1)
        with self.assertRaises(SystemExit):
            first.run()
        second = self.trainer(num_epochs=2)
        second.run()
        self.assertEqual(second.trained, [])
        self.assertEqual(second.validated, [1])

    def test_validation_progress_only_after_successful_sync_on_rank_zero(self):
        lines = []

        class T(Trainer):
            def _maybe_val_sync(self, batch_index):
                if batch_index == 150:
                    raise RuntimeError("sync failed")
                self.synced.append(batch_index)

        install(T, self.C, log=lines.append)
        trainer = T(self.root, num_epochs=1)
        trainer.synced = []
        trainer.rank = 0
        for i in (0, 1, 49, 50, 100):
            trainer._maybe_val_sync(i)
        with self.assertRaisesRegex(RuntimeError, "sync failed"):
            trainer._maybe_val_sync(150)
        trainer.rank = 1
        trainer._maybe_val_sync(200)
        self.assertEqual(trainer.synced, [0, 1, 49, 50, 100, 200])
        self.assertEqual(lines, ["BEVERIN_VALIDATION_BATCHES=50", "BEVERIN_VALIDATION_BATCHES=100"])

    def test_resume_with_validation_done_does_not_revalidate(self):
        self.trainer(num_epochs=2).run()
        again = self.trainer(num_epochs=2)
        again.run()
        self.assertEqual(again.validated, [])

    def test_incomplete_validation_file_does_not_suppress_retry(self):
        self.trainer(num_epochs=1).run()
        path = self.root / "epochs/epoch-0/val_metrics.json"
        invalid = (
            "{", "{}", '{"loss_epoch": NaN}', '{"loss_epoch": true}',
            '{"loss_epoch": 1, "eal_epoch": null}',
        )
        for bad in invalid:
            with self.subTest(contents=bad):
                path.write_text(bad)
                retry = self.trainer(num_epochs=1)
                retry.run()
                self.assertEqual(retry.validated, [0])
                self.assertEqual(retry.trained, [])
                self.assertEqual(json.loads(path.read_text())["loss_epoch"], 1.0)

    def test_nonfinite_validation_is_never_archived(self):
        class InvalidTrainer(Trainer):
            def val_epoch(self, epoch):
                return {"loss_epoch": 0.5, "eal_epoch": float("nan")}

        install(InvalidTrainer, self.C, log=lambda line: None)
        with self.assertRaisesRegex(ValueError, "finite loss and metrics"):
            InvalidTrainer(self.root, num_epochs=1).run()
        self.assertFalse((self.root / "epochs/epoch-0/val_metrics.json").exists())

    def test_archive_refuses_a_mid_epoch_save(self):
        ring_save(self.root, 1, 3, 8, "w")
        with self.assertRaises(RuntimeError):
            archive_epoch(self.root, 1)


if __name__ == "__main__":
    unittest.main()
