"""Small counterexamples for the CPU-only report checks."""
import itertools
import unittest

import numpy as np

from scripts.audit.ablation import select, subsets
from scripts.audit.common import groups, pick
from scripts.audit.direction import decompose
from scripts.audit.diversity import matrix, pool_distances, squared
from scripts.audit.sensitivity import omit, resample


class ReportChecks(unittest.TestCase):
    def test_informative_pairs(self):
        p = np.array([[1, 0], [0, 1], [1, 0], [1, 1], [0, 0]])
        result = decompose(p)
        self.assertEqual((result["mixed"], result["low_wins"], result["low_pp"]), (3, 2, 10))
        self.assertEqual(decompose(p[:, ::-1])["low_pp"], -10)
        self.assertEqual(decompose(np.ones((2, 2)))["low_pp"], 0)

    def test_frozen_groups(self):
        g = groups(400, 4)
        np.testing.assert_array_equal(g[2, 1], [42, 52, 62, 72])
        np.testing.assert_array_equal(pick(np.ones(400), g), g[..., 0])
        with self.assertRaises(ValueError):
            groups(402, 4)

    def test_ablation_isolation(self):
        x = np.arange(264)[None, :]
        arms = subsets(x)
        np.testing.assert_array_equal(arms["conditional"], x[:, 8:136])
        np.testing.assert_array_equal(arms["null"], x[:, 136:])
        self.assertTrue((arms["contrast"] == -128).all())
        self.assertEqual(arms["hal"].item(), 7)
        self.assertEqual(arms["last_rms"].item(), 6)

    def test_lexicographic_validation(self):
        grid = [dict(matches=h, macro=m, C=c) for h, m, c in
                [(4, 0.75, 1), (5, 0.5, 1), (5, 0.5, .01), (5, None, .001)]]
        self.assertEqual(select(grid)["C"], .01)

    def test_uniform_matches_exhaustive_enumeration(self):
        data = np.array([[0], [4], [4], [1], [10], [8]])
        d = squared(data)
        exhaustive = [np.mean([d[i, j] for i, j in itertools.combinations(pool, 2)])
                      for pool in itertools.product([0, 1], [2, 3], [4, 5])]
        a, b = pool_distances(d, 2, np.array([0, 2, 4]))
        self.assertAlmostEqual(a, exhaustive[0])
        self.assertAlmostEqual(b, np.mean(exhaustive))
        with self.assertRaises(ValueError):
            pool_distances(d, 2, np.array([1, 0, 5]))
        with self.assertRaises(ValueError):
            matrix([], 3, "rgb")

    def test_leave_one_out(self):
        np.testing.assert_array_equal(omit(np.array([1., 3., 5.])), [4, 3, 2])

    def test_shared_draws_and_strata(self):
        a = np.tile(np.arange(10)[:, None], (1, 10))
        b = a.T / 10
        means, interval, radius = resample([np.stack((a, b, -b))], 901, 100)
        np.testing.assert_allclose(means, [450, 45, -45])
        np.testing.assert_allclose(interval[:, 0], [450, 450])
        np.testing.assert_allclose(interval[:, 1], -interval[::-1, 2])
        self.assertGreater(radius, 0)


if __name__ == "__main__":
    unittest.main()
