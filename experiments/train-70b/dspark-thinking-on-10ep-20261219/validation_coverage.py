"""Replay the ten planned validation samplers using only held-out sequence lengths."""

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SAMPLER_SHA = "6c4ea4019cfdb016513240dffe3d29d0f1e41b5664a63b2534794efada3658df"
LENGTHS_SHA = "1c23ae6154e70d6a7f25dbd318bf95c07fd60d14551c011080387b32bccf894f"


def load_sampler(trainer):
    path = trainer / "src/speculators/train/distributed_batch_sampler.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SAMPLER_SHA:
        raise ValueError("unexpected Speculators sampler")
    spec = importlib.util.spec_from_file_location("distributed_batch_sampler", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MultipackDistributedBatchSamplerV2


def replay(sampler, lengths, epoch, ranks, seed):
    """Check synchronized packs and count each original split index across all ranks."""
    counts = np.zeros(len(lengths), dtype=np.int64)
    order = hashlib.sha256()
    rank_rows = []
    steps = None
    for rank in range(ranks):
        loader = sampler(
            batch_max_length=8192, lengths=lengths, num_replicas=ranks, rank=rank, seed=seed
        )
        loader.set_epoch(epoch)
        batches = list(loader)
        if not batches or (steps is not None and steps != len(batches)):
            raise ValueError("unbalanced validation steps")
        steps = len(batches)
        sizes = np.asarray([len(batch) for batch in batches], dtype="<i4")
        indices = np.concatenate(batches)
        if (sizes == 0).any() or (indices < 0).any() or (indices >= len(lengths)).any():
            raise ValueError("empty batch or invalid row index")
        tokens = np.add.reduceat(lengths[indices], np.cumsum(np.r_[0, sizes[:-1]]))
        if (tokens > 8192).any():
            raise ValueError("validation pack exceeds context length")
        counts += np.bincount(indices, minlength=len(lengths))
        rank_rows.append(len(indices))
        order.update(sizes.tobytes())
        order.update(indices.astype("<i4").tobytes())

    permutation = np.random.default_rng(seed + epoch).permutation(len(lengths))
    missing = np.flatnonzero(counts == 0)
    tail = permutation[len(lengths) - len(missing) :]
    if (counts > 1).any() or len(missing) >= ranks or not np.array_equal(np.sort(tail), missing):
        raise ValueError("duplicate validation rows or unexpected omissions")
    return {
        "epoch": epoch + 1,
        "synchronized_batches": steps,
        "unique_rows": sum(rank_rows),
        "unpacked_rows": len(missing),
        "unpacked_tokens": int(lengths[missing].sum()),
        "rank_min_rows": min(rank_rows),
        "rank_max_rows": max(rank_rows),
        "rank_order_sha256": order.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trainer", type=Path, help="pinned Speculators checkout")
    parser.add_argument("lengths", type=Path, help="one held-out input length per line")
    args = parser.parse_args()
    plan = json.loads(Path(__file__).with_name("schedule.json").read_text())
    raw = args.lengths.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LENGTHS_SHA:
        raise ValueError("unexpected held-out lengths")
    lengths = np.fromstring(raw.decode("ascii"), dtype=np.int64, sep="\n")
    if (
        len(lengths) != plan["validation_rows_per_epoch"]
        or not 0 < lengths.min() <= lengths.max() <= 8192
    ):
        raise ValueError("incorrect held-out split or sequence lengths")
    sampler = load_sampler(args.trainer)
    rows = [
        replay(sampler, lengths, e["epoch"] - 1, plan["ranks"], plan["sampler_seed"])
        for e in plan["epochs"]
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
