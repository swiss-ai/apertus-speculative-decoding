"""Match aggregate supervision without dropping eligible on-mode conversations."""

from collections import defaultdict
from itertools import product


def choose_off(deltas, on_examples, on_supervised, on_inputs):
    """Columns are (conversation, change in supervision, change in prompt tokens, turn count)."""
    import numpy as np
    from scipy.optimize import linprog

    if not deltas:
        raise ValueError("no shared clean training conversations")
    ds, dp, count = np.array([r[1:] for r in deltas], dtype=np.int64).T
    matrix = np.array([ds / 8192.0, dp / 8192.0, count], dtype=np.float64)
    target = on_examples * 0.5
    priority = np.random.default_rng(0).uniform(0.5, 1.5, count.size) * count
    result = linprog(
        -priority, A_eq=matrix, b_eq=[0.0, 0.0, target], bounds=(0.0, 1.0), method="highs-ds"
    )
    feasible_half = result.success
    if not feasible_half:
        if result.status != 2:
            raise ValueError(f"mixture optimization failed: {result.message}")
        # The maximum feasible off fraction under the two token constraints.
        result = linprog(
            -count.astype(float),
            A_eq=matrix[:2],
            b_eq=[0.0, 0.0],
            bounds=(0.0, 1.0),
            method="highs-ds",
        )
        if not result.success:
            raise ValueError(result.message)
        target = float(count @ result.x)
    take = result.x > 0.5
    fractional = np.flatnonzero((result.x > 1e-7) & (result.x < 1.0 - 1e-7))
    if len(fractional) > 3:
        raise ValueError("expected at most three fractional decisions in a basic LP solution")
    # Choose the nearest integer vertex, then repair the exact supervision sum.
    base_s, base_p = int(ds[take].sum()), int(dp[take].sum())
    best = None
    for values in product((False, True), repeat=len(fractional)):
        flip = np.asarray(values, dtype=int) - take[fractional]
        s, p = base_s + int(ds[fractional] @ flip), base_p + int(dp[fractional] @ flip)
        score = (abs(s) + abs(p), abs(s), values)
        if best is None or score < best:
            best = score
    take[fractional] = best[2]
    need_s, need_p = -int(ds[take].sum()), -int(dp[take].sum())
    if need_s or need_p:
        # For each possible supervision adjustment retain the alternatives nearest
        # the one- and two-conversation prompt correction. This also handles a
        # residual that no single conversation can cancel.
        by_s = defaultdict(dict)
        for j, (s, p) in enumerate(zip(ds.tolist(), dp.tolist(), strict=True)):
            sign = -1 if take[j] else 1
            s, p = s * sign, p * sign
            slot = by_s[s]
            for wanted in (need_p, need_p / 2, 0):
                if wanted not in slot or abs(p - wanted) < abs(slot[wanted][0] - wanted):
                    slot[wanted] = (p, j)
        repairs = [(abs(need_p), ())] if not need_s else []
        repairs.extend((abs(need_p - p), (i,)) for p, i in by_s.get(need_s, {}).values())
        for s, candidates in by_s.items():
            for p, i in candidates.values():
                for other_p, j in by_s.get(need_s - s, {}).values():
                    if i != j:
                        repairs.append((abs(need_p - p - other_p), (i, j)))
        if not repairs:
            raise ValueError(f"no exact integer supervision correction for {need_s} tokens")
        for i in min(repairs)[1]:
            take[i] = not take[i]
    s, p = int(ds[take].sum()), int(dp[take].sum())
    if s or abs(p) > 0.0001 * on_inputs or not take.any():
        raise ValueError(f"whole-response budget mismatch: supervision={s}, prompt={p}")
    return {deltas[i][0] for i in np.flatnonzero(take)}, {
        "target_half_feasible": feasible_half,
        "continuous_off_example_target": target,
        "actual_off_examples": int(count[take].sum()),
        "on_arm_examples": on_examples,
        "on_arm_supervised_tokens": on_supervised,
        "actual_mixed_input_token_delta": p,
        "max_unpadded_input_relative_difference": 0.0001,
    }


def balanced_bins(lengths, bins, seed):
    """Longest-processing-time-first packing, deterministic with seeded tie breaking."""
    import heapq

    import numpy as np

    bins = int(bins)
    if bins > len(lengths):
        raise ValueError("more distributed packs than examples")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(lengths))
    indices = shuffled[np.argsort(-lengths[shuffled], kind="stable")]
    order = rng.permutation(bins).tolist()
    groups = [[] for _ in range(bins)]
    heap = [(0, g) for g in order]
    heapq.heapify(heap)
    for i in indices.tolist():
        load, group = heap[0]
        groups[group].append(i)
        heapq.heapreplace(heap, (load + int(lengths[i]), group))
    groups = [groups[g] for g in order]
    for members in groups:
        rng.shuffle(members)
    return max(load for load, _ in heap), groups


def paired_packs(lengths_a, lengths_b, replicas, capacity=8192):
    import math

    import numpy as np

    arrays = [np.asarray(x, dtype=np.int32) for x in (lengths_a, lengths_b)]
    if any(len(a) == 0 or np.min(a) <= 0 or np.max(a) > capacity for a in arrays):
        raise ValueError("empty or overlength training rows")
    steps = max(math.ceil(int(a.sum()) / (replicas * capacity)) for a in arrays)
    while True:
        attempts = [balanced_bins(a, steps * replicas, 0) for a in arrays]
        largest = max(x[0] for x in attempts)
        if largest <= capacity:
            return steps, [x[1] for x in attempts]
        # Surplus pack capacity resolves indivisible long sequences.
        steps += max(1, math.ceil(steps * (largest / capacity - 1)))
