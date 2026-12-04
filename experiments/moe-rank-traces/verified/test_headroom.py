import itertools
import unittest

import numpy as np
from headroom import calibrate, committed, counts_for_block, fit_calibration


class HeadroomTest(unittest.TestCase):
    def test_exact_bound_matches_enumeration_on_short_mtp_blocks(self):
        p = np.array([[0.9, 0.3, 0.1], [0.8, 0.7, 0.2], [0.7, 0.5, 0.3]])
        possible = [w for w in itertools.product(range(1, 5), repeat=3) if sum(w) == 6]
        for a in itertools.product(range(4), repeat=3):
            y = np.array(a)
            counts = counts_for_block(p, y)
            self.assertEqual(counts["oracle"], max(committed(y, w) for w in possible))
            self.assertGreaterEqual(counts["oracle"], counts["confidence"])

    def test_degenerate_bins_keep_depth_prior_and_monotone_prefixes(self):
        train = np.full((40, 3), 0.8)
        accepted = np.tile(np.arange(4), 10)
        model = fit_calibration(train, accepted)
        got = calibrate(np.array([[0.1, 0.1, 0.1], [1.0, 1.0, 1.0]]), model)
        np.testing.assert_allclose(got, [[0.75, 0.5, 0.25], [0.75, 0.5, 0.25]])
