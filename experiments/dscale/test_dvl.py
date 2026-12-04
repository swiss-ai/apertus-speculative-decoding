"""CPU invariants for the independent DScale replay."""

import itertools
import unittest

import numpy as np
import torch
from dvl import (
    DEPTH,
    FEATURES,
    allocate,
    dcut_acceptance,
    draft_features,
    loss,
    outcomes,
    predictor,
    with_context,
)
from fit import cohorts, regression


class ProtocolTests(unittest.TestCase):
    def test_features_and_loss(self):
        logits = torch.zeros(2, DEPTH, 16)
        hidden = torch.ones(2, DEPTH, 2)
        f = draft_features(logits, hidden, torch.ones(2, 64), torch.ones(16, 32))
        a = with_context(f, 2)
        self.assertEqual(a.shape, (2, FEATURES))
        torch.testing.assert_close(a[0, :16], torch.zeros(16))
        self.assertAlmostEqual(a[0, 16].item(), -np.log(16), places=5)
        self.assertAlmostEqual(a[0, 17].item(), np.log(16), places=5)
        self.assertEqual(a[0, DEPTH * 18].item(), 2)
        self.assertEqual(a[0, -25:].tolist(), [2, 0, 0, 1] + [0] * 21)
        self.assertEqual(predictor()(a).shape, (2, 15))
        value = loss(torch.zeros(2, 15), torch.tensor([7, 8]))
        self.assertAlmostEqual(float(value), np.log(2) + 0.02 * 0.25, places=5)

    def test_rounding_cummin_and_both_adjustments(self):
        p = np.array([[0.9, 0.9, 0.9], [0.3, 0.9, 0.4]])
        seed, grown = allocate(p, 6)
        self.assertEqual(seed.tolist(), [3, 1])
        self.assertEqual(grown.tolist(), [4, 2])
        self.assertEqual(allocate(p, 3)[1].tolist(), [2, 1])
        self.assertEqual(allocate(p, 2)[1].tolist(), [1, 1])

    def test_oracle_and_same_score_optimum(self):
        probs = np.array([[0.8, 0.7, 0.1], [0.6, 0.5, 0.3], [0.9, 0.6, 0.1]])
        for counts in itertools.product(range(4), repeat=3):
            labels = np.array(counts)
            feasible = [np.array(w) for w in itertools.product(range(4), repeat=3) if sum(w) == 3]
            best = max(np.minimum(w, labels).sum() for w in feasible)
            best_scores = max(sum(probs[i, :k].sum() for i, k in enumerate(w)) for w in feasible)
            r = outcomes(probs, labels, slots_per_request=2)
            self.assertEqual(r["oracle"], best)
            self.assertEqual(r["budget"], 6)
            for k in ["uniform", "dvl", "ranked"]:
                self.assertLessEqual(r[k], best)
            for w in feasible:
                if np.isclose(sum(probs[i, :k].sum() for i, k in enumerate(w)), best_scores):
                    self.assertEqual(r["ranked"], np.minimum(w, labels).sum())

    def test_greedy_dcut_uses_only_top1_draft_probabilities(self):
        features = np.zeros((2, FEATURES))
        positions = np.arange(DEPTH) * 18 + 16
        features[0, positions] = -0.02
        features[1, positions] = -1.0
        self.assertEqual(dcut_acceptance(features, np.array([10, 0]), 3), 4)

    def test_cohort_admission_stays_prompt_disjoint(self):
        streams = {k: (None, list(range(n))) for k, n in zip("abcd", (2, 3, 1, 0), strict=True)}
        batches = list(cohorts(streams, 2))
        self.assertEqual(
            batches, [[("a", 0), ("b", 0)], [("a", 1), ("b", 1)], [("b", 2), ("c", 0)]]
        )
        s = regression([np.array([[1.0, 0], [1, 1]])], [np.array([1, 2])])
        self.assertEqual(s["cummin"], {"mae": 0, "r2": 1})


if __name__ == "__main__":
    unittest.main()
