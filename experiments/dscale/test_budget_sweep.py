"""Verify prefix budgets against the original replay and exhaustive allocations."""

import itertools
import unittest

import numpy as np
from budget_sweep import DEPTH, WIDTH, evaluate_cohorts, sweep_allocations


class BudgetSweepTests(unittest.TestCase):
    def test_exact_oracle_at_every_budget(self):
        widths = np.array(list(itertools.product(range(WIDTH), repeat=3)))
        slot_totals = widths.sum(1)
        scores = np.ones((3, DEPTH))
        for counts in ((0, 0, 0), (15, 15, 15), (0, 8, 15), (7, 4, 2), (12, 0, 1)):
            realized = np.minimum(widths, counts).sum(1)
            result = sweep_allocations(counts, {"archived_dscale": scores}, np.log(scores))
            for budget in range(WIDTH):
                feasible = realized[slot_totals == len(counts) * budget]
                self.assertEqual(result["oracle"][:, budget].sum(), feasible.max())
                for accepted in result.values():
                    self.assertLessEqual(accepted[:, budget].sum(), feasible.max())
            for accepted in result.values():
                np.testing.assert_array_equal(accepted[:, 0], [0, 0, 0])
                np.testing.assert_array_equal(accepted[:, -1], counts)

    def test_archive_and_sweep_match_for_all_budgets(self):
        from dvl import dcut_acceptance, outcomes

        rng = np.random.default_rng(578)
        for n in (1, 2, 8):
            counts = rng.integers(WIDTH, size=n)
            for scores in (rng.random((n, DEPTH)), np.ones((n, DEPTH))):
                top_logp = -rng.random((n, DEPTH), dtype=np.float32)
                features = np.zeros((n, DEPTH * 18), dtype=np.float32)
                features[:, 16::18] = top_logp
                sweep = sweep_allocations(counts, {"archived_dscale": scores}, top_logp.cumsum(1))
                for slot in range(1, WIDTH + 1):
                    reference = outcomes(scores, counts, slot)
                    for selected, archived in (
                        ("uniform", "uniform"),
                        ("oracle", "oracle"),
                        ("dscale_algorithm1", "dvl"),
                        ("archived_dscale", "ranked"),
                    ):
                        self.assertEqual(sweep[selected][:, slot - 1].sum(), reference[archived])
                    self.assertEqual(
                        sweep["dcut"][:, slot - 1].sum(), dcut_acceptance(features, counts, slot)
                    )

    def test_stable_dcut_ties_and_underflow(self):
        scores = np.vstack(
            [np.full(DEPTH, -1001.0), np.full(DEPTH, -1000.0), np.full(DEPTH, -1000.0)]
        )
        result = sweep_allocations([DEPTH] * 3, {}, scores)
        np.testing.assert_array_equal(result["dcut"][:, 1], [0, 3, 0])

    def test_omission_refills_and_recomputes_live_context(self):
        lengths = {"a": 2, "b": 3, "c": 1, "d": 0}
        calls = []

        def score(requests, live):
            calls.append((requests, live))
            return np.ones(live, dtype=int), {}, np.zeros((live, DEPTH))

        repeats = list(evaluate_cohorts(lengths, score, concurrency=2))
        self.assertEqual([counts.size for _, counts, _ in repeats], [2, 2, 2])
        calls.clear()
        repeats = list(evaluate_cohorts(lengths, score, concurrency=2, omit="a"))
        self.assertEqual(calls, [((("b", 0), ("c", 0)), 2), ((("b", 1),), 1), ((("b", 2),), 1)])
        self.assertEqual([counts.size for _, counts, _ in repeats], [2, 1, 1])


if __name__ == "__main__":
    unittest.main()
