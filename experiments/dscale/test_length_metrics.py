import unittest

import numpy as np
from length_metrics import DRAWS, bootstrap_weights, prediction_rows, summarize


class TestPromptInference(unittest.TestCase):
    def test_half_up_coherent_length_and_oracle(self):
        labels = np.array([1, 0, 15])
        truth = np.arange(15) < labels[:, None]
        raw = np.zeros((3, 15))
        raw[0, :2] = [0.25, 0.8]
        stats = prediction_rows({"test": raw, "oracle": truth}, labels)
        np.testing.assert_array_equal(stats["test/exact"], [1, 1, 0])
        np.testing.assert_array_equal(stats["oracle/exact"], 1)
        np.testing.assert_array_equal(stats["oracle/brier"], 0)
        self.assertAlmostEqual(stats["test/predicted_depth"][0].sum(), 0.5)

    def test_bootstrap_preserves_prompts_per_workload_and_pairs(self):
        w = bootstrap_weights(["a", "a", "b"])
        self.assertEqual(w.shape, (DRAWS + 1, 3))
        np.testing.assert_array_equal(w[:, :2].sum(1), 2)
        np.testing.assert_array_equal(w[:, 2], 1)
        data = {}
        for workload, prompt, labels in (("a", "p", [15]), ("a", "q", [0, 2]), ("b", "r", [7])):
            y = np.array(labels)
            truth = np.arange(15) < y[:, None]
            rows = prediction_rows({"dcut": truth, "equal": truth}, y)
            for name in ("equal", "dcut"):
                rows[f"{name}/kept"] = np.minimum(y[:, None], np.arange(16))
            data[workload, prompt] = {k: v.sum(0) for k, v in rows.items()}
        s = summarize(data, [("equal", "dcut")], ("equal", 8))
        self.assertEqual(s["steps"], 4)
        self.assertEqual(s["allocation"]["dcut"]["kept"][7], 16)
        self.assertEqual(s["allocation"]["dcut"]["smallest_budget_matching_dcut_eight"], 8)
        for value in s["paired"]["equal minus dcut"]["committed_per_step"].values():
            np.testing.assert_array_equal(value, 0)
        self.assertEqual(s["development_choice"]["gain_over_dcut_eight"]["high"], 0)
