import unittest

import numpy as np
from replay import PLACEMENTS, expert_union, local_widths, replay_block


class CohortReplayTest(unittest.TestCase):
    def test_prefix_budget_and_equal_score_ties(self):
        confidence = np.ones((3, 3))
        widths, prediction = local_widths(confidence)
        self.assertEqual(widths[0].tolist(), [4, 1, 1])
        self.assertTrue(np.all((widths >= 1) & (widths <= 4)))
        self.assertTrue(np.all(widths.sum(axis=1) == 6))
        self.assertTrue(np.all(prediction == 6))
        self.assertEqual(len(np.unique(widths, axis=0)), len(widths))

    def test_scalar_reference_for_union_constrained_oracle_and_anchor_policy(self):
        rng = np.random.default_rng(20261204)
        n, width, layers, k = 4, 4, 3, 4
        for _ in range(20):
            routes = rng.integers(0, 256, size=(n, width, layers, k), dtype=np.uint8)
            last = rng.integers(0, 256, size=(n, layers, k), dtype=np.uint8)
            confidence = rng.uniform(0.97, 1.0, (n, width - 1))
            accepted = rng.integers(0, width, n)
            widths, predicted = local_widths(confidence)
            commits, unions, selected = [], [], []
            for w in widths:
                selected.append(np.concatenate([r[:v] for r, v in zip(routes, w, strict=True)]))
                unions.append(
                    sum(len(set(selected[-1][:, layer].ravel())) for layer in range(layers))
                )
                commits.append(sum(min(v, a + 1) for v, a in zip(w, accepted, strict=True)))
            self.assertEqual(expert_union(routes, widths).tolist(), unions)
            actual = replay_block(routes, last, confidence, accepted)
            matched = [
                i
                for i, u in enumerate(unions)
                if abs(u - unions[0]) <= 0.005 * unions[0] and commits[i] == commits[0]
            ]
            allowed = np.flatnonzero(predicted >= 0.99 * predicted[0])
            self.assertEqual(actual["matched_alternatives"], len(matched) - 1)
            for placement in PLACEMENTS:

                def cost(s, name=placement):
                    ranks = s // 128 if name == "contiguous" else s % 2
                    return sum(
                        max(np.bincount(ranks[:, layer].ravel(), minlength=2))
                        for layer in range(layers)
                    )

                costs = [cost(s) for s in selected]
                prior = [cost(np.repeat(last, w, axis=0)) for w in widths]
                causal = min(allowed, key=lambda i: prior[i])
                self.assertEqual(actual[f"{placement}_causal_load"], costs[causal])
                self.assertEqual(actual[f"{placement}_causal_committed"], commits[causal])
                self.assertEqual(actual[f"{placement}_oracle_load"], min(costs[i] for i in matched))


if __name__ == "__main__":
    unittest.main()
