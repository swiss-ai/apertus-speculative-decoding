import copy
import hashlib
import unittest

from compare_pilots import paired_rows
from regenerate import SAMPLING

KEY = "opb-0000001"


def row(turn, prompt, completion):
    seed = int.from_bytes(hashlib.sha256(f"{KEY}/{turn}".encode()).digest()[:4], "big") >> 1
    return {
        "id": f"{KEY}_gen{turn}",
        "status": "generated",
        "prompt_tokens": len(prompt),
        "input_ids": prompt + completion,
        "reasoning_started": False,
        "reasoning_finished": False,
        "answer_complete": True,
        "ancestor_incomplete": False,
        "finish_reason": "stop",
        "seed": seed,
        "max_tokens": SAMPLING["max_tokens"],
    }


class PairedPilotTest(unittest.TestCase):
    def test_changed_prompt_tokens_raise_until_histories_diverge(self):
        first = [row(0, [1, 3], [15, 2]), row(1, [1, 4], [2])]
        for i in (0, 1):
            second = copy.deepcopy(first)
            second[i]["input_ids"][1] += 1
            with self.subTest(turn=i), self.assertRaisesRegex(ValueError, "native prompt tokens"):
                paired_rows({KEY: first}, {KEY: second})

        second = [row(0, [1, 3], [16, 2]), row(1, [1, 6, 8], [17])]
        result = paired_rows({KEY: first}, {KEY: second})
        self.assertEqual(result["coverage"]["first_turn_exact_prompt_tokens"], 1)
        self.assertEqual(result["coverage"]["same_history_exact_prompt_tokens"], 1)
        self.assertEqual(result["coverage"]["same_history_exact_completions"], 0)
        self.assertEqual(result["turn_flags"]["row_training_filters"]["both"], 1)
        self.assertEqual(result["turn_flags"]["row_training_filters"]["clariden_only"], 1)

    def test_sampling_errors_raise_even_after_a_divergent_answer(self):
        first = [row(0, [1], [19, 2]), row(1, [1, 4], [2])]
        for field in ("seed", "max_tokens"):
            second = [row(0, [1], [20, 2]), row(1, [1, 7], [2])]
            second[1][field] += 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "seed or native"):
                paired_rows({KEY: first}, {KEY: second})

    def test_unrenderable_turns_need_no_completion_tokens(self):
        skipped = {
            "id": f"{KEY}_gen0",
            "status": "context_exhausted",
            "ancestor_incomplete": False,
            "prompt_tokens": 262145,
        }
        result = paired_rows({KEY: [skipped]}, {KEY: [skipped]})
        self.assertEqual(result["coverage"]["same_history_exact_prompt_tokens"], 0)
        self.assertEqual(result["turn_flags"]["generated"]["neither"], 1)
        self.assertEqual(result["turn_flags"]["row_training_filters"]["both"], 0)
        with self.assertRaises(ValueError):
            paired_rows({KEY: [skipped]}, {KEY: []})


if __name__ == "__main__":
    unittest.main()
