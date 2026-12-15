"""CPU tests of the isolated CIFAR-10 early selection and paired design."""
import unittest

import numpy as np

from scripts.cifar_probe_rank import K_VALUES, P, Q, aucs, differences, groups, pick
from scripts.cifar_probe_report import compare


class ProbeTests(unittest.TestCase):
    def test_seed_isolation(self):
        active = set()
        for phase in ("smoke", "fit", "validation", "confirmation", "paired"):
            first, size = Q[phase]
            seeds = set(range(first, first+size))
            self.assertFalse(active & seeds)
            active |= seeds
        self.assertEqual(Q["validation"], P["validation"])
        first, size = P["confirmation"]
        self.assertFalse(active & set(range(first, first+size)))

    def test_causal_features(self):
        f = Q["features"]
        self.assertEqual(max(f["rms"]), f["time"])
        self.assertEqual(f["time"] - f["window"] + 1, 192)

    def test_pairs_invariant_to_class_offsets(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(40, 5))
        y = np.r_[np.ones(10), np.zeros(30)]
        y[10] = 1
        y[1] = 0
        d, label, w, scale, support = differences(x, y)
        shifted = x + np.arange(40)[:, None] % 10 * 100
        np.testing.assert_allclose(d, differences(shifted, y)[0])
        self.assertEqual(support, [4, 0] + [3]*8)
        self.assertAlmostEqual(w[:4].sum(), w[4:7].sum())
        self.assertAlmostEqual(w.sum(), len(y))
        np.testing.assert_allclose(d[label == 1], -d[label == 0])
        self.assertTrue((scale > 0).all())

    def test_no_usable_pairs(self):
        with self.assertRaises(ValueError):
            differences(np.zeros((20, 2)), np.zeros(20))

    def test_groups_cover_all_images_once(self):
        for k in K_VALUES:
            g = groups(400, k)
            np.testing.assert_array_equal(np.sort(g.ravel()), np.arange(400))
            self.assertTrue(np.all(np.diff(g, axis=1) == 10))
            np.testing.assert_array_equal(pick(np.zeros(400), g), g[:, 0])
            np.testing.assert_array_equal(pick(np.arange(400), g), g[:, -1])
        with self.assertRaises(ValueError):
            groups(410, 4)

    def test_auc_support(self):
        y = np.r_[np.ones(50), np.zeros(50)]
        y[0] = 0
        score = aucs(y, y)
        self.assertEqual(score["macro"], 1.0)
        self.assertNotIn("airplane", score["by_class"])
        self.assertEqual(len(score["by_class"]), 9)
        self.assertIsNone(aucs(y, np.ones(100))["macro"])

    def test_paired_class_resampling(self):
        a = np.repeat([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], 4)
        b = np.repeat([0, 1, 0, 0, 0, 0, 0, 0, 0, 0], 4)
        result = compare(a, b)
        self.assertEqual((result["gains"], result["losses"], result["net"]), (8, 4, 4))
        self.assertEqual(result["interval_pp"], [10, 10])
        self.assertNotIn("gains", compare(a, (a + b) / 2))


if __name__ == "__main__":
    unittest.main()
