"""Read the verified DSpark state with the Clariden trainer. No training loop."""

import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from epoch_order import check_optimizer, pack_ids, pinned_schedule
from pilot_gate import file_hash

STEP = 21460
PREVIOUS = "826445"
SCAN = "852c22566c2d852e389260dc702182406b587e6f9a83c5061b14a94c89723604"


def next_packs(path, schedule):
    if file_hash(path) != schedule["training_packs_sha256"]:
        raise ValueError("pack file changed")
    with np.load(path, allow_pickle=False) as data:
        if data["dataset_modes"].any():
            raise ValueError("found thinking-off records")
        order = pack_ids(schedule, int(data["replicas"]), len(data["hashes"]))
        return order[STEP].tolist()


def inputs(run, output):
    from ten_preflight import verify_resume

    if not os.statvfs(run).f_flag & os.ST_RDONLY:
        raise RuntimeError("the production run must be mounted read-only")
    resume = verify_resume(run, PREVIOUS, STEP, 25400, SCAN, full=True)
    schedule = pinned_schedule()
    if platform.machine() != "aarch64" or not torch.version.cuda or torch.cuda.device_count() != 4:
        raise RuntimeError("expected one Clariden node with four CUDA GPUs")
    resume.update(
        torch_version=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        job=os.environ["SLURM_JOB_ID"],
        next_update=STEP + 1,
        next_packs=next_packs(Path(os.environ["DSPARK_TRAIN_PACKS"]), schedule),
        target_revision=schedule["target_revision"],
    )
    with (output / "inputs.json").open("x") as stream:
        print(json.dumps(resume, indent=2), file=stream)


def restore(run, output):
    import multi_epoch
    import transformers
    from safetensors import safe_open
    from speculators.models.dspark.core import DSparkDraftModel
    from speculators.train import checkpointer, distributed
    from speculators.train.cli import _build_from_config_only
    from speculators.train.trainer import Trainer, TrainerConfig

    schedule = pinned_schedule()
    root = run / "checkpoints"
    multi_epoch.install(Trainer, checkpointer.BaseCheckpointer)
    distributed.maybe_setup_distributed()
    try:
        if distributed.get_world_size() != 4:
            raise ValueError("expected four diagnostic ranks")
        model = _build_from_config_only(DSparkDraftModel, str(root / "0"), None, None)
        cfg = TrainerConfig(
            lr=schedule["peak_lr"],
            muon_lr=schedule["peak_lr"],
            optimizer="muon",
            num_epochs=len(schedule["epochs"]),
            save_path=str(root),
            resume_from_checkpoint=True,
            fsdp_shard=True,
        )
        # Only the length enters scheduler setup. No dataloader or trainer loop runs.
        trainer = Trainer(model, cfg, range(schedule["updates_per_epoch"]), range(1))
        check_optimizer(trainer, schedule)
        if trainer.global_step != STEP or trainer.checkpointer.previous_epoch != 0:
            raise RuntimeError("checkpoint changed")
        counts = {}
        for opt in trainer.optimizers:
            counts[type(opt).__name__] = len(opt.state)
            for group in opt.param_groups:
                for param in group["params"]:
                    if not opt.state.get(param):
                        raise ValueError("missing optimizer state")
        if set(counts) != {"Muon", "AdamW"}:
            raise ValueError("unexpected optimizers")
        rank = distributed.get_rank()
        with safe_open(root / "0/model.safetensors", framework="pt") as saved:
            for name, param in model.named_parameters():
                local = param.to_local()
                if not local.is_cuda or not torch.isfinite(local).all().item():
                    raise ValueError(f"invalid restored parameter {name}")
                if param.requires_grad:
                    # Every rank participates in the gather. The source omits frozen weights.
                    full = param.detach().full_tensor()
                    if rank == 0 and not torch.equal(full.cpu(), saved.get_tensor(name)):
                        raise ValueError(f"parameter differs from checkpoint {name}")
                    del full
        result = dict(
            rank=rank,
            step=trainer.global_step,
            optimizers=counts,
            rates=[s.get_last_lr() for s in trainer.schedulers],
            transformers=transformers.__version__,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        with (output / f"restore-{rank}.json").open("x") as stream:
            print(json.dumps(result, indent=2), file=stream)
    finally:
        distributed.maybe_destroy_distributed()


if __name__ == "__main__":
    action = {"inputs": inputs, "restore": restore}[sys.argv[1]]
    action(Path(sys.argv[2]), Path(sys.argv[3]))
