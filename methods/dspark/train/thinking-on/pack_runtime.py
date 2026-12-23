"""Use the frozen full-epoch pack order and attest the data consumed by each optimizer update."""

import hashlib
import json
import os
import time
from pathlib import Path


def install(Trainer, schedule=None):
    import numpy as np
    import speculators.models.dflash.core as dflash
    import speculators.train.data as data_module
    import speculators.train.dataloader as loaders
    from speculators.train.recovery import BatchRecoveryCoordinator

    final_only = os.environ.get("DSPARK_TEN_EPOCH") == "1" and os.environ.get(
        "DSPARK_TEN_FINAL_MARKER"
    )
    source = Path(os.environ["DSPARK_TRAIN_PACKS"])
    with np.load(source, allow_pickle=False) as archive:
        plan = dict(archive)
    rank = int(os.environ["RANK"])
    world = int(plan["replicas"])
    if int(os.environ["WORLD_SIZE"]) != world:
        raise ValueError("planned DP world size differs from torchrun")
    if not 0 <= rank < world:
        raise ValueError("invalid training rank")
    steps = len(plan["hashes"]) // world
    order = None
    if os.environ.get("DSPARK_TEN_EPOCH") == "1" and schedule is None:
        from epoch_order import pinned_schedule

        schedule = pinned_schedule()
    if schedule is not None:
        from epoch_order import check_optimizer, pack_ids

        if hashlib.sha256(source.read_bytes()).hexdigest() != schedule["training_packs_sha256"]:
            raise ValueError("wrong training packs for the epoch schedule")
        order = pack_ids(schedule, world, len(plan["hashes"]))
        original_setup = Trainer.setup_optimizer

        def setup_optimizer(self):
            original_setup(self)
            check_optimizer(self, schedule)
            if final_only and (
                not self.resume_from_checkpoint or self.global_step != schedule["total_updates"]
            ):
                raise ValueError("validation requires the final checkpoint")
            if os.environ.get("DSPARK_TEN_PILOT") == "1" and self.global_step >= 640:
                raise ValueError("this allocation already reached its checkpoint limit")
            if os.environ.get("DSPARK_TEN_EPOCH") == "1" and os.environ.get("DSPARK_TEN_FROM"):
                start = int(os.environ["DSPARK_TEN_FROM"])
                stop = int(os.environ["BEVERIN_SEGMENT_STEPS"]) or schedule["total_updates"]
                if not self.resume_from_checkpoint or not start <= self.global_step < stop:
                    raise ValueError("trainer outside the verified continuation range")

        Trainer.setup_optimizer = setup_optimizer

    expected_lengths = str(plan["length_sha256"])
    original_load = data_module.load_from_disk

    def tensor_dataset(path):
        dataset = original_load(path)
        return (
            dataset.with_format("torch")
            if Path(path).resolve() == source.parent.resolve()
            else dataset
        )

    data_module.load_from_disk = tensor_dataset
    original = loaders.MultipackDistributedBatchSamplerV2

    class FixedSampler(original):
        def _generate_batches(self, epoch):
            if self._cached_generated_batches[0] == epoch:
                return self._cached_generated_batches[1]
            if (
                not 0 <= epoch < (1 if order is None else len(schedule["epochs"]))
                or self.num_replicas != world
                or self.rank != rank
                or self.max_batches is not None
            ):
                raise ValueError("matched corpus requires its full frozen pack schedule")
            offsets = plan["offsets"]
            slots = (
                range(rank, len(offsets) - 1, world)
                if order is None
                else order[epoch * steps : (epoch + 1) * steps, rank]
            )
            batches = [plan["indices"][offsets[s] : offsets[s + 1]] for s in slots]
            self._cached_generated_batches = (epoch, batches)
            return batches

    def select_sampler(**kwargs):
        lengths = np.asarray(kwargs["lengths"], dtype="<i4")
        if hashlib.sha256(lengths).hexdigest() == expected_lengths:
            return FixedSampler(**kwargs)
        return original(**kwargs)  # common independent validation split

    loaders.MultipackDistributedBatchSamplerV2 = select_sampler
    train_epoch = Trainer.train_epoch
    prepare = BatchRecoveryCoordinator.consume
    optimize = Trainer._optimizers_step
    state = {}
    out = Path(os.environ["BEVERIN_DEPLOYMENT"]) / f"consumed-rank{rank:03d}-pid{os.getpid()}.jsonl"

    def train(self, epoch):
        if final_only:
            raise ValueError("training disabled during final validation recovery")
        if not isinstance(self.train_loader.batch_sampler, FixedSampler):
            raise ValueError("training loader does not match the pinned sequence-length digest")
        if order is not None and divmod(self.global_step, steps) != (
            epoch,
            self._resume_local_step,
        ):
            raise ValueError("epoch or skip disagrees with the next global pack")
        state["trainer"] = self
        try:
            return train_epoch(self, epoch)
        finally:
            state.pop("trainer", None)

    def consume(self, batch, **kwargs):
        if self.phase == "training":
            step = state["trainer"].global_step
            slot = step * world + rank if order is None else int(order[step, rank])
            document_ids = batch["document_ids"].numpy().reshape(-1)
            tokens = batch["input_ids"].numpy().reshape(-1)
            mask = batch["loss_mask"].numpy().reshape(-1)
            real = document_ids[document_ids >= 0]
            lens = np.bincount(real)
            h = hashlib.sha256()
            start = 0
            for n in lens.tolist():
                h.update(np.asarray(tokens[start : start + n], dtype="<i4").tobytes())
                h.update(np.asarray(mask[start : start + n], dtype="u1").tobytes())
                start += n
            actual = h.hexdigest()
            counts = plan["counts"][slot].tolist()
            if (
                batch["error_records"]
                or actual != plan["hashes"][slot].decode()
                or len(lens) != sum(counts[:2])
                or len(real) != counts[4]
                or int(mask.sum()) != sum(counts[2:4])
            ):
                raise ValueError(
                    f"training batch differs from its frozen real-token ledger at {slot}"
                )
            state["document_ids"] = document_ids
            state["next"] = {
                "step": step + 1,
                "rank": rank,
                "counts": counts,
                "fingerprint": actual,
            }
            if order is not None:
                state["next"].update(pack_id=slot, epoch=step // steps)
        return prepare(self, batch, **kwargs)

    sample = dflash.select_anchors

    def measured_anchors(loss_mask, num_anchors, block_size):
        positions, valid = sample(loss_mask, num_anchors, block_size)
        receipt = state.get("next")
        if receipt is not None:
            if "on_anchors" in receipt or num_anchors != 512 or block_size != 8:
                raise ValueError("unexpected DSpark anchor draw for a training update")
            picked = positions[valid].detach().cpu().numpy()
            slot = receipt.get("pack_id", (receipt["step"] - 1) * world + rank)
            lo, hi = plan["offsets"][slot : slot + 2]
            modes = plan["dataset_modes"][plan["indices"][lo:hi]]
            off = int(modes[state["document_ids"][picked]].sum())
            receipt.update(on_anchors=len(picked) - off, off_anchors=off)
        return positions, valid

    dflash.select_anchors = measured_anchors

    def step(self):
        receipt = state.pop("next")
        if "on_anchors" not in receipt:
            raise ValueError("optimizer ran without a measured DSpark anchor draw")
        result = optimize(self)
        receipt["completed_unix_ns"] = time.time_ns()
        with out.open("a") as stream:
            stream.write(json.dumps(receipt, separators=(",", ":")) + "\n")
        return result

    Trainer.train_epoch = train
    BatchRecoveryCoordinator.consume = consume
    Trainer._optimizers_step = step
