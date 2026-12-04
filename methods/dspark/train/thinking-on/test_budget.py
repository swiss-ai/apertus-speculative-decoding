import array
import collections
import tempfile
import unittest
from pathlib import Path

import numpy as np
from budget import choose_off, paired_packs
from datasets import load_from_disk
from match_training import Row, arrow_dataset, save_packs


class MatchedBudgetTest(unittest.TestCase):
    def test_preserves_whole_examples_and_exact_supervision(self):
        deltas = [(i, (i % 3 - 1) * 100, (i % 5 - 2) * 12, 1) for i in range(120)]
        selected, stats = choose_off(deltas, 120, 50000, 80000)
        self.assertTrue(stats["target_half_feasible"])
        self.assertEqual(sum(ds for i, ds, _, _ in deltas if i in selected), 0)
        self.assertLessEqual(abs(sum(dp for i, _, dp, _ in deltas if i in selected)), 8)
        self.assertAlmostEqual(len(selected), 60, delta=3)

    def test_infeasible_half_retains_full_input_population(self):
        selected, stats = choose_off([(0, 0, 0, 1), (1, -10, 0, 1), (2, -20, 0, 1)], 10, 1000, 1500)
        self.assertFalse(stats["target_half_feasible"])
        self.assertEqual(selected, {0})

    def test_pack_and_hf_roundtrip(self):
        lengths = [80, 50, 35, 22, 12, 11, 10, 8, 8, 7] * 10
        alternate = lengths[3:] + lengths[:3]
        steps, packs = paired_packs(lengths, alternate, 2, capacity=100)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "tokens.bin"
            items = []
            with raw.open("wb") as out:
                for i, n in enumerate(lengths):
                    items.append(Row(str(i), n, 3, out.tell(), "on", False, False))
                    array.array("I", list(range(n))).tofile(out)
            for shape, groups in zip((lengths, alternate), packs, strict=True):
                self.assertEqual(len(groups), 2 * steps)
                self.assertEqual(
                    collections.Counter(x for g in groups for x in g),
                    collections.Counter(range(len(lengths))),
                )
                self.assertTrue(all(sum(shape[i] for i in g) <= 100 for g in groups))
            folder = root / "on-only"
            arrow_dataset(folder, raw, iter(items))
            actual = load_from_disk(str(folder))
            self.assertEqual(actual[0]["input_ids"], list(range(lengths[0])))
            self.assertEqual(actual[0]["loss_mask"], [0] * 3 + [1] * (lengths[0] - 3))
            totals = save_packs(folder, raw, items, packs[0], 2)
            self.assertEqual(totals["on_tokens"], sum(lengths) - 3 * len(items))
            with np.load(folder / "training-packs.npz") as archive:
                self.assertEqual(len(archive["hashes"]), steps * 2)


if __name__ == "__main__":
    unittest.main()
