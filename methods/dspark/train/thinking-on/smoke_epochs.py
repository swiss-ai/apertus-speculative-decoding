"""Run the pinned trainer on CPU with synthetic Arrow rows and interrupted validation."""

import argparse
import array
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import checkpoint_ring
import multi_epoch
import numpy as np
import torch
from epoch_order import learning_rate
from export_training import audit_consumption
from match_training import Row, arrow_dataset, save_packs
from pack_runtime import install
from safetensors.torch import save_file
from speculators.models.dflash import core
from speculators.train import checkpointer, data, dataloader
from speculators.train.trainer import Trainer, TrainerConfig

STEPS = 12
EPOCHS = 10


class StopValidation(Exception):
    pass


class TinyHead(torch.nn.Linear):
    dtype = torch.float32

    def forward(self, input_ids, loss_mask, **kwargs):
        core.select_anchors(loss_mask, 512, 8)
        loss = super().forward(input_ids.flatten()[:4].float() / 100).float().square().mean()
        return None, loss, {"loss": loss.detach()}

    def save_pretrained(self, folder, state_dict):
        folder.mkdir(parents=True, exist_ok=True)
        save_file(state_dict, str(folder / "model.safetensors"))
        (folder / "config.json").write_text('{"dtype":"float32"}\n')


class CPUTrainer(Trainer):
    stop_at = None
    interrupt_val = None

    def setup_model(self):
        self.device_type = "cpu"
        self.local_rank = torch.device("cpu")
        if self.checkpointer.previous_epoch != -1:
            self.checkpointer.load_model_state_dict(self.model)

    def _deadline_reached(self):
        return self.global_step == self.stop_at

    def val_epoch(self, epoch):
        if self.interrupt_val == epoch:
            self.maybe_save_checkpoint("interrupted")
            raise StopValidation
        return super().val_epoch(epoch)


def exercise(out):
    if not __debug__:
        raise RuntimeError("smoke checks require enabled assertions")
    out.mkdir(parents=True, exist_ok=False)
    # The tiny model emits only loss. The production admission requires all DSpark metrics.
    os.environ.pop("DSPARK_TEN_EPOCH", None)
    os.environ.pop("DSPARK_TEN_PILOT", None)
    torch.manual_seed(42)
    folder = out / "data"
    cache = out / "tokens.uint32"
    items = []
    with cache.open("wb") as stream:
        for i in range(2 * STEPS):
            n = 28 + i % 8
            items.append(Row(str(i), n, 4, stream.tell(), "on", False, False))
            array.array("I", range(i, i + n)).tofile(stream)
    arrow_dataset(folder, cache, [*items, items[0]])
    packs = [[i, i + 1] for i in range(0, len(items), 2)]
    totals = save_packs(folder, cache, items, packs, 1)
    packfile = folder / "training-packs.npz"
    jobs = out / "deployments" / "synthetic"
    jobs.mkdir(parents=True)
    os.environ.update(
        DSPARK_TRAIN_PACKS=str(packfile),
        RANK="0",
        WORLD_SIZE="1",
        BEVERIN_DEPLOYMENT=str(jobs),
        BEVERIN_CHECKPOINT_RING="1",
    )
    schedule = {
        "ranks": 1,
        "updates_per_epoch": STEPS,
        "total_updates": STEPS * EPOCHS,
        "sampler_seed": 0,
        "warmup_updates": 1,
        "peak_lr": 0.0003,
        "training_packs_sha256": hashlib.sha256(packfile.read_bytes()).hexdigest(),
        "epochs": [
            {
                "epoch": e + 1,
                "pack_order_sha256": hashlib.sha256(
                    np.random.default_rng(e).permutation(STEPS).astype("<u4").tobytes()
                ).hexdigest(),
            }
            for e in range(EPOCHS)
        ],
    }
    install(CPUTrainer, schedule)
    checkpoint_ring.install(CPUTrainer, torch)
    events = []
    multi_epoch.install(CPUTrainer, checkpointer.BaseCheckpointer, log=events.append)
    dataset = data.ArrowDataset(max_len=8192, datapath=folder, train_ratio=0.96, split="train")
    assert len(dataset.data) == len(items)
    assert isinstance(dataset.data[0]["input_ids"], torch.Tensor)
    collate = data.CollateFn(80, hidden_size=1, num_target_layers=1)

    def batch(rows):
        return collate(
            [
                {
                    "input_ids": r["input_ids"],
                    "loss_mask": r["loss_mask"],
                    "lengths": torch.tensor([r["seq_len"]]),
                }
                for r in rows
            ]
        )

    root = out / "checkpoints"
    root.mkdir()
    config = TrainerConfig(
        lr=0.0003,
        muon_lr=0.0003,
        optimizer="muon",
        num_epochs=EPOCHS,
        save_path=str(root),
        resume_from_checkpoint=True,
        checkpoint_freq=0.5,
    )

    def start(step):
        sampler = dataloader.MultipackDistributedBatchSamplerV2(
            batch_max_length=80, lengths=np.array([r.n for r in items]), num_replicas=1, rank=0
        )
        loader = torch.utils.data.DataLoader(dataset.data, batch_sampler=sampler, collate_fn=batch)
        val = torch.utils.data.DataLoader(dataset.data, batch_size=2, collate_fn=batch)
        trainer = CPUTrainer(TinyHead(4, 2), config, loader, val)
        assert trainer.global_step == step
        assert all(s.last_epoch == step for s in trainer.schedulers)
        assert all(
            opt.param_groups[0]["lr"] == learning_rate(schedule, step) for opt in trainer.optimizers
        )
        if step:
            assert all(opt.state for opt in trainer.optimizers)
            assert all(torch.isfinite(p).all() for p in trainer.model.parameters())
        return trainer

    with (
        patch.object(checkpointer, "get_current_device", return_value="cpu"),
        patch.object(torch.accelerator, "synchronize", return_value=None),
    ):
        for previous, stop in [(0, 5), (5, 12), (12, 17), (17, 120)]:
            trainer = start(previous)
            if stop % STEPS:
                trainer.stop_at = stop
            else:
                trainer.interrupt_val = stop // STEPS - 1
            try:
                trainer.run_training()
            except SystemExit as exc:
                assert stop % STEPS and exc.code == 0
            except StopValidation:
                assert not stop % STEPS
            else:
                raise ValueError("trainer skipped planned interruption")
            state = json.loads((root / "0/training_state.json").read_text())
            assert state == {
                "epoch": (stop - 1) // STEPS,
                "global_step": stop,
                "local_step": stop % STEPS,
            }
            assert checkpoint_ring.read_marker(root / "0")["global_step"] == stop
            assert checkpoint_ring.verify_directory(root / "0", torch, 0, 1)
        resumed = start(STEPS * EPOCHS)
        resumed.run_training()
        assert resumed.global_step == STEPS * EPOCHS
    finished = [
        json.loads(e.split(" ", 1)[1])["epoch"]
        for e in events
        if e.startswith("BEVERIN_EPOCH_VALIDATION ")
    ]
    assert finished == list(range(EPOCHS))
    assert sum(e.startswith("BEVERIN_PENDING_VALIDATION ") for e in events) == 2
    counts = audit_consumption(jobs.parent, packfile, STEPS * EPOCHS, schedule)
    assert counts["replayed_rank_updates"] == 0
    assert all(counts[k] == v * EPOCHS for k, v in totals.items())
    result = {
        "verified_rank_updates": counts["verified_rank_updates"],
        "resume_steps": [5, 12, 17, 120],
        "validated_epochs": len(finished),
        "complete": True,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    exercise(ap.parse_args().out)
