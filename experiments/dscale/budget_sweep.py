"""Prefix allocation on matched, full-width request-step replay cohorts."""

from collections import deque

import numpy as np

DEPTH = 15
WIDTH = DEPTH + 1


def request_batches(stream_lengths, *, concurrency=8, omit=None):
    """Refill after completed streams in sorted prompt order, then drain."""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    if any(length < 0 for length in stream_lengths.values()):
        raise ValueError("stream lengths must be nonnegative")
    waiting = deque(
        (key, 0, length) for key, length in sorted(stream_lengths.items()) if key != omit and length
    )
    active = []
    while waiting or active:
        while len(active) < concurrency and waiting:
            active.append(waiting.popleft())
        yield tuple((key, row) for key, row, _ in active)
        active = [(key, row + 1, length) for key, row, length in active if row + 1 < length]


def _ranked_rows(scores):
    # Stable row-major ties use admission order and put a shallower slot first.
    return np.argsort(-scores.ravel(), kind="stable") // scores.shape[1]


def ranked_prefixes(scores, candidates):
    """Allocate the requested number of draft slots from monotone prefix scores."""
    return np.bincount(_ranked_rows(scores)[:candidates], minlength=len(scores))


def _ranked_sweep(scores):
    n, depth = scores.shape
    increments = np.zeros((n, depth + 1), dtype=int)
    np.add.at(increments, (_ranked_rows(scores), np.repeat(np.arange(1, depth + 1), n)), 1)
    return increments.cumsum(axis=1)


def _dscale_seed(q):
    return np.floor(q.sum(1) + 0.5).astype(int).clip(1, q.shape[1] + 1)


def _adjust_one(q, widths, direction):
    if direction > 0:
        rows = np.flatnonzero(widths <= q.shape[1])
        row = rows[q[rows, widths[rows] - 1].argmax()]
    else:
        rows = np.flatnonzero(widths > 1)
        row = rows[q[rows, widths[rows] - 2].argmin()]
    widths[row] += direction


def allocate(scores, slots):
    """DScale Algorithm 1, including the archived anchor-inclusive rounding rule."""
    q = np.minimum.accumulate(scores, axis=1)
    n, depth = q.shape
    if not n <= slots <= n * (depth + 1) or not np.isfinite(q).all():
        raise ValueError("invalid budget or prefix probabilities")
    seed = _dscale_seed(q)
    widths = seed.copy()
    delta = slots - int(widths.sum())
    for _ in range(abs(delta)):
        _adjust_one(q, widths, 1 if delta > 0 else -1)
    return seed, widths


def _dscale_sweep(q):
    n, depth = q.shape
    seed = _dscale_seed(q)
    seed_slots = int(seed.sum())
    result = np.empty((n, depth + 1), dtype=int)
    for direction, end in ((1, n * (depth + 1)), (-1, n)):
        widths = seed.copy()
        for slots in range(seed_slots, end + direction, direction):
            if slots % n == 0:
                result[:, slots // n - 1] = widths - 1
            if slots != end:
                _adjust_one(q, widths, direction)
    return result


def sweep_allocations(counts, reach_scores, dcut_log_reach):
    """Return accepted drafts per row for each policy at slots 1 through 16.

    Supply the cohort in admission order. Learned inputs are finite [0, 1]
    reach scores. D-cut uses the original cumulative log confidences, so a
    probability underflow cannot turn distinguishable candidates into ties.
    """
    counts = np.asarray(counts)
    n = len(counts)
    if (
        counts.shape != (n,)
        or not n
        or not np.issubdtype(counts.dtype, np.integer)
        or np.any((counts < 0) | (counts > DEPTH))
    ):
        raise ValueError("expected nonempty integer accepted-prefix lengths in [0, 15]")
    dcut = np.asarray(dcut_log_reach)
    if (
        dcut.shape != (n, DEPTH)
        or np.any(np.isnan(dcut) | (dcut > 0))
        or np.any(dcut[:, 1:] > dcut[:, :-1])
    ):
        raise ValueError("expected nonincreasing cumulative log-confidence prefixes")
    positional = np.arange(DEPTH)
    allocated = {
        "uniform": np.broadcast_to(np.arange(WIDTH), (n, WIDTH)),
        "dcut": _ranked_sweep(dcut),
        # Every acceptable slot has unit value. Its predecessors do too.
        "oracle": _ranked_sweep((positional < counts[:, None]).astype(int)),
    }
    for policy, raw in reach_scores.items():
        scores = np.asarray(raw)
        if (
            policy in {*allocated, "dscale_algorithm1"}
            or scores.shape != (n, DEPTH)
            or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))
        ):
            raise ValueError(f"invalid reach scores for {policy!r}")
        q = np.minimum.accumulate(scores, axis=1)
        allocated[policy] = _ranked_sweep(q)
        if policy == "archived_dscale":
            allocated["dscale_algorithm1"] = _dscale_sweep(q)
    expected = n * np.arange(WIDTH)
    outcomes = {}
    for policy, prefixes in allocated.items():
        if not np.array_equal(prefixes.sum(0), expected) or np.any(
            (prefixes < 0) | (prefixes > DEPTH)
        ):
            raise RuntimeError(f"invalid prefix allocation for {policy!r}")
        outcomes[policy] = np.minimum(counts[:, None], prefixes)
    if not np.array_equal(outcomes["oracle"].sum(0), np.minimum(expected, counts.sum())):
        raise RuntimeError("hindsight allocation failed to achieve the exact bound")
    return outcomes


def evaluate_cohorts(stream_lengths, score_batch, *, concurrency=8, omit=None):
    """Stream a sweep and re-score live context whenever a cohort is rebuilt.

    ``score_batch(requests, live)`` returns labels, learned reach scores, and
    D-cut log reach scores for each requested row, in request order.
    """
    for requests in request_batches(stream_lengths, concurrency=concurrency, omit=omit):
        counts, scores, dcut = score_batch(requests, len(requests))
        if len(counts) != len(requests):
            raise ValueError("cohort scorer returned the wrong number of rows")
        yield requests, counts, sweep_allocations(counts, scores, dcut)
