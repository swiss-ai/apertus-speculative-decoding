import tempfile
import unittest
from pathlib import Path

import numpy as np
from check_prefix_scores import compare_scores, score, verify_trial
from chonk_prefix_cases import ARMS, fixture_groups, request_case, write


class ForcedPrefixTests(unittest.TestCase):
    def test_fixture_covers_every_acceptance_and_mixes_short_windows(self):
        for depth in ARMS.values():
            groups = fixture_groups(depth)
            self.assertEqual(groups["full"], [(depth, n) for n in range(depth + 1)])
            widths, counts = zip(*groups["ragged"], strict=True)
            self.assertTrue(all(0 <= count <= width for width, count in groups["ragged"]))
            self.assertGreater(len(set(widths)), 1)
            self.assertGreater(len(set(counts)), 1)

    def test_extracts_item_id_from_pinned_completion_id(self):
        internal = "cmpl-chonk-prefix-full-1-snapshot-k5-r0-0-3c2f57a1"
        self.assertEqual(request_case(internal), "chonk-prefix-full-1-snapshot-k5-r0-0")
        self.assertIsNone(request_case("cmpl-ordinary-0-3c2f57a1"))

    def test_verifies_real_drafts_and_rejected_position(self):
        inputs = [1, 2, 3, 4]
        for accepted in range(4):
            output = inputs[: accepted + 1] + [90, 91]
            trace = {
                "offered": 3,
                "accepted": accepted,
                "verifier_inputs": inputs,
                "output_tokens": output[1:-1],
            }
            verify_trial(trace, output, 3, accepted, "case")
            trace["output_tokens"][-1] = inputs[min(accepted + 1, 3)]
            with self.assertRaisesRegex(ValueError, "forced prefix"):
                verify_trial(trace, output, 3, accepted, "case")

    def test_score_requires_matching_history_and_finite_vocab(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write(root / "test.verify.json", {"position": 1, "case": "test", "history_ids": [7, 2]})
            np.array([1.0, 0.5], dtype="<f4").tofile(root / "test.verify.f32")
            _, logits = score(root, "test", "verify", [7, 2])
            np.testing.assert_array_equal(logits, [1.0, 0.5])
            with self.assertRaisesRegex(ValueError, "different token history"):
                score(root, "test", "verify", [7, 3])
            np.array([1.0, np.nan], dtype="<f4").tofile(root / "test.verify.f32")
            with self.assertRaisesRegex(ValueError, "Invalid vocabulary"):
                score(root, "test", "verify", [7, 2])

    def test_score_bounds_and_diagnostics(self):
        serial = np.array([5.0, 4.95, 1.0, -1.0])
        result = compare_scores(serial, serial + np.array([-0.08, 0.0, 0.01, 0.0]))
        self.assertTrue(result["passed"])
        self.assertFalse(result["same_argmax"])
        self.assertAlmostEqual(result["left_top_two_gap"], 0.05)
        self.assertGreater(result["centered_max_abs"], 0.0)
        self.assertFalse(compare_scores(serial, serial + 0.11)["passed"])
        with self.assertRaisesRegex(ValueError, "Vocabulary dimensions"):
            compare_scores(serial, serial[:2])


if __name__ == "__main__":
    unittest.main()
