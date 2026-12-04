"""Exercise the pinned trainer's Arrow loader, native collator and delivered-batch checks on CPU."""

import argparse
import array
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from budget import paired_packs
from export_training import audit_consumption
from match_training import Row, arrow_dataset, save_packs
from pack_runtime import install
from speculators.train import data, dataloader
from speculators.train.recovery import BatchRecoveryCoordinator


def exercise(out):
    import numpy as np

    out.mkdir(parents=True, exist_ok=False)
    folder = out / "dataset"
    jobs = out / "deployment" / "smoke"
    jobs.mkdir(parents=True)
    path = out / "tokens.uint32"
    items = []
    with path.open("wb") as file:
        for i, n in enumerate([45, 37, 25, 32, 45, 12, 31, 17]):
            items.append(Row(str(i), n, 4, file.tell(), "off" if i % 2 else "on", False, False))
            array.array("I", list(range(n))).tofile(file)
    steps, schedules = paired_packs([r.n for r in items], [r.n for r in items], 1, 100)
    arrow_dataset(folder, path, [*items, items[0]])
    totals = save_packs(folder, path, items, schedules[0], 1)
    os.environ.update(
        DSPARK_TRAIN_PACKS=str(folder / "training-packs.npz"),
        WORLD_SIZE="1",
        RANK="0",
        BEVERIN_DEPLOYMENT=str(jobs),
    )

    class Trainer:
        def _optimizers_step(self):
            pass

        def train_epoch(self, epoch):
            dataset = data.ArrowDataset(
                max_len=8192, datapath=folder, train_ratio=0.9, split="train"
            )
            if not isinstance(dataset.data[0]["input_ids"], torch.Tensor):
                raise ValueError("prepared dataset did not yield torch tensors")
            collate = data.CollateFn(100, hidden_size=1, num_target_layers=1)
            recovery = BatchRecoveryCoordinator("training", device=torch.device("cpu"))
            for idxs in self.train_loader.batch_sampler:
                actual = []
                for i in idxs:
                    row = dataset.data[int(i)]
                    actual.append(
                        {
                            "input_ids": row["input_ids"],
                            "loss_mask": row["loss_mask"],
                            "lengths": torch.tensor([row["seq_len"]]),
                        }
                    )
                batch = collate(actual)
                recovery.consume(batch)
                from speculators.models.dflash import core as dflash

                dflash.select_anchors(batch["loss_mask"], 512, 8)
                self._optimizers_step()
                self.global_step += 1

    install(Trainer)
    trainer = Trainer()
    trainer.rank, trainer.global_step = 0, 0
    trainer.train_loader = SimpleNamespace(
        batch_sampler=dataloader.MultipackDistributedBatchSamplerV2(
            batch_max_length=100, lengths=np.array([r.n for r in items]), num_replicas=1, rank=0
        )
    )
    trainer.train_epoch(0)
    counts = audit_consumption(jobs.parent, folder / "training-packs.npz", steps)
    if not all(counts[k] == v for k, v in totals.items()):
        raise ValueError("synthetic real optimizer receipts disagree")
    result = {
        "steps": steps,
        "verified_rank_updates": counts["verified_rank_updates"],
        "arrow_tensor_format": True,
        "complete": True,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    exercise(ap.parse_args().out)
