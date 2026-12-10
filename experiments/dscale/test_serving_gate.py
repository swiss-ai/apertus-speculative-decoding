"""Check timing accounting and the deployment's runtime-aware budget objective."""

import unittest

from engine_probe import visible_tokens
from engine_profile import DCUT_WIDTHS, PrefixController, cost_cell
from engine_trial import summarize
from serving_gate import projected_rate


class ServingGateTests(unittest.TestCase):
    def test_natural_agreement_requires_matching_termination(self):
        self.assertEqual(visible_tokens([1, 9, 3], [9]), visible_tokens([1, 9, 4], [9]))
        self.assertNotEqual(visible_tokens([1, 9, 3], [9]), visible_tokens([1, 3, 9], [9]))

    def test_dcut_chooses_using_expected_progress(self):
        workload = "math-gsm8k"
        profile = {(workload, 8, width, "dcut"): width for width in DCUT_WIDTHS}
        cohorts = [
            (
                workload,
                {
                    "live": 8,
                    "dcut_expected_committed": [8] * 16,
                    "accepted": {"dcut": list(range(16))},
                },
            )
        ]
        result = projected_rate(cohorts, profile, "dcut", None)
        self.assertEqual(result["width_counts"], {4: 1})
        self.assertEqual(result["committed"], 11)
        self.assertEqual(result["projected_committed_tokens_per_second"], 2750)

    def test_replay_correction_can_only_lower_the_candidate_gain(self):
        key = "math-gsm8k", 2, 4, "uniform"
        cohorts = [(key[0], {"live": 2, "accepted": {"uniform": list(range(16))}})]
        profile = {key: 10}
        result = projected_rate(cohorts, profile, "uniform", 4, realization={key: 0.8})
        self.assertEqual(result["projected_committed_tokens_per_second"], 400)
        result = projected_rate(cohorts, profile, "uniform", 4, realization={key: 0.8}, upper=True)
        self.assertEqual(result["projected_committed_tokens_per_second"], 500)
        result = projected_rate(cohorts, profile, "uniform", 4, realization={})
        self.assertIsNone(result["projected_committed_tokens_per_second"])
        self.assertEqual(result["missing_replay_cells"], [key])

    def test_profile_rejects_padded_and_downsized_draft_passes(self):
        valid = {
            "prefill": False,
            "scheduled": [2, 6],
            "executed_target_tokens": 8,
            "proposed_shape": [2, 15],
            "step_ms": 10,
            "committed_tokens": 5,
            "host_ms": {},
            "gpu_ms": {},
        }
        self.assertEqual(cost_cell([valid], 2, 4)["committed_per_request_step"], 2.5)
        self.assertEqual(cost_cell([valid], 2, 4)["ragged_steps"], 1)
        with self.assertRaisesRegex(ValueError, "target forward executed"):
            cost_cell([{**valid, "executed_target_tokens": 12}], 2, 4)
        with self.assertRaisesRegex(ValueError, "proposal was narrower"):
            cost_cell([{**valid, "proposed_shape": [2, 3]}], 2, 4)

    def test_dcut_controller_preserves_prefix_score_order(self):
        import numpy as np

        logs = np.stack((-0.1 * np.arange(1, 16), -1.0 * np.arange(1, 16)))
        choices = PrefixController("dcut", dcut_costs={(2, w): w for w in DCUT_WIDTHS})
        np.testing.assert_array_equal(choices.allocate(logs, None), [6, 0])

    def test_trial_counts_only_matching_prefix_as_useful(self):
        rows = [
            {
                "prompt_sha256": "a",
                "token_ids": [1, 2, 3],
                "latency_ms": 11,
                "ttft_ms": 2,
                "finish_reason": "stop",
            }
        ]
        result = summarize(rows, 2, {"a": {"token_ids": [1, 4, 3, 9], "finish_reason": "length"}})
        self.assertEqual(result["useful_output_tokens_per_second"], 0.5)
        self.assertEqual(result["greedy_tokens_agree"], 2)
        self.assertEqual(result["greedy_tokens_compared"], 4)
        self.assertEqual(result["p95_latency_ms"], 11)
        mismatched_stop = {"a": {"token_ids": [1, 2, 3], "finish_reason": "length"}}
        self.assertEqual(summarize(rows, 2, mismatched_stop)["exact_prompts"], 0)


if __name__ == "__main__":
    unittest.main()
