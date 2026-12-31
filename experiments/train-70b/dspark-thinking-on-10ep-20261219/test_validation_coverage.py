"""Check validation coverage without a trainer install or any training data."""

import numpy as np
import pytest
from validation_coverage import replay


def packs(rows_by_rank):
    class Fixed:
        def __init__(self, *, rank, **kwargs):
            self.rank = rank

        def set_epoch(self, epoch):
            self.epoch = epoch

        def __iter__(self):
            assert self.epoch == 1
            return iter(rows_by_rank[self.rank])

    return Fixed


def test_coverage_includes_only_rows_the_sampler_yields():
    lengths = np.arange(10, 15)
    indices = np.random.default_rng(1).permutation(len(lengths))
    first, second, third, fourth, last = indices
    sampler = packs([[[first], [third]], [[second], [fourth]]])
    result = replay(sampler, lengths, epoch=1, ranks=2, seed=0)
    assert result["epoch"] == result["synchronized_batches"] == 2
    assert result["unique_rows"] == 4
    assert result["unpacked_rows"] == 1
    assert result["unpacked_tokens"] == lengths[last]

    missing_interior = packs([[[last], [third]], [[second], [fourth]]])
    with pytest.raises(ValueError, match="unexpected omissions"):
        replay(missing_interior, lengths, epoch=1, ranks=2, seed=0)

    complete = packs([[[first], [third, last]], [[second], [fourth]]])
    full = replay(complete, lengths, epoch=1, ranks=2, seed=0)
    assert full["unique_rows"] == 5 and full["unpacked_rows"] == 0
    assert full["rank_order_sha256"] != result["rank_order_sha256"]


@pytest.mark.parametrize(
    "rows, error",
    [
        ([[[0]], [[0, 1]]], "duplicate"),
        ([[[0]], [[1], [2]]], "unbalanced"),
        ([[[0]], [[3]]], "invalid row"),
        ([[[0]], [[]]], "empty batch"),
        ([[[1]], [[0, 2]]], "context length"),
    ],
)
def test_invalid_validation_batches(rows, error):
    with pytest.raises(ValueError, match=error):
        replay(packs(rows), np.array([4000, 4000, 5000]), epoch=1, ranks=2, seed=0)
