"""Independent identities for the frozen MNIST analyses."""
import unittest
from itertools import combinations, permutations, product
from math import comb

import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

from scripts.final_checks import ceiling as c, opposite as o, pooling as p
from scripts.final_checks import audit_mnist, audit_rgb, cases, onsets
from scripts.final_checks.audit import Ledger


class FinalCheckTests(unittest.TestCase):
    def test_audit_rejects_loss_of_fractional_expectations(self):
        book = Ledger()
        book.start("Fixture")
        with self.assertRaises(ValueError):
            book.test("Uniform", [684.5], [684.5])
        with self.assertRaises(ValueError):
            book.test("Integer count", [684.2], [684])
        book.test("Uniform", [684.5, 90], [684.5, 90], decimals=1)
        self.assertEqual(book.tests[-1]["values"], "684.5 | 90")

    def test_onset_grid_preserves_paired_times_and_ties(self):
        x = np.array([[1, 1], [1, 2], [1, 2], [0, 3], [0, 3], [3, 1], [0, 3], [0, 0]])
        y = np.array([1, 0, 1, 0, 0, 1, 1, 0], bool)
        d = np.repeat([0, 1], 4)
        got = onsets.auc_grid(x, d, y, 13, 743)
        rng = np.random.default_rng(743)
        need = np.zeros_like(got)
        for label in (0, 1):
            pos = np.flatnonzero((d == label) & y)
            neg = np.flatnonzero((d == label) & ~y)
            a, b = (np.vstack([idx, rng.choice(idx, (13, len(idx)))]) for idx in (pos, neg))
            for i, (u, v) in enumerate(zip(a, b)):
                pairs = [np.sign(x[k]-x[j]) for k, j in product(u, v)]
                need[i] += .25*(1+np.mean(pairs, axis=0))
        np.testing.assert_allclose(got, need)

    def test_pairwise_pixel_spread_excludes_same_pool(self):
        values = np.arange(5*2*6).reshape(5, 2, 3, 2)
        values[2] = 0
        for x in (values, values[:, :1]):
            distances = [np.square(a-b).mean() for left, right in combinations(x, 2) for a, b in product(left, right)]
            self.assertAlmostEqual(audit_mnist.spread(x), np.mean(distances))

    def test_rgb_limits_preserve_the_class(self):
        v = np.repeat([1, -1], 50)
        np.testing.assert_array_equal(audit_rgb.limits(v, dict(seed=41, repeats=100)), [0, 0])
        groups = audit_rgb.pools(50, 80, 4)
        np.testing.assert_array_equal(np.sort(groups.flatten()), np.arange(50, 130))
        self.assertTrue((np.diff(groups, axis=1) == 10).all())
        with self.assertRaises(ValueError):
            audit_rgb.pools(50, 79, 4)

    def test_cases_include_every_outcome_once(self):
        sample = cases.choose()
        self.assertEqual([r["cell"] for r in sample], list(cases.CELLS))
        self.assertEqual(sum(r["population"] for r in sample), 2682)
        self.assertTrue(all(r["hal_seed"] != r["rms_seed"] for r in sample))
        self.assertEqual(cases.display_arrays(sample).shape, (4, 2, 28, 28))

    def test_pooled_pair_identity_and_midranks(self):
        digits = np.repeat([0, 1], [4, 5])
        bad = np.array([0, 1, 1, 1, 0, 0, 0, 1, 1])
        scores = np.array([1, 1, 3, 2, 2, 1, 4, 1, 2])
        conf = np.array([.5, .99, .8, .8, .9, .4, .5, .6, .5])
        a = p.measures(scores[:, None], bad, conf)[0]
        self.assertAlmostEqual(a[0], roc_auc_score(bad, scores))
        self.assertAlmostEqual(a[1], spearmanr(bad, scores).statistic)
        self.assertAlmostEqual(a[2], spearmanr(-conf, scores).statistic)
        comp = p.composition(scores, digits, bad)
        same = [roc_auc_score(bad[digits == d], scores[digits == d]) for d in (0, 1)]
        self.assertAlmostEqual(np.mean(same), comp["macro_auc"])
        self.assertAlmostEqual(np.average(same, weights=[3, 6]), comp["same_weighted_auc"])
        self.assertAlmostEqual(a[0], (9*comp["same_weighted_auc"]+11*comp["cross_auc"])/20)

    def test_selection_cells_and_ties(self):
        choices = o.lower(np.ones((3, 10, 4, 2)), 41)
        np.testing.assert_array_equal(choices[1], choices[0])
        np.testing.assert_array_equal(choices[1], np.random.default_rng(41).integers(2, size=(10, 4)))
        h, r = np.array([0, 1, 1, 0, 1]), np.array([0, 1, 0, 1, 0])
        cells = o.cells(np.array([0, 1, 1, 1, 1], bool), h, r)
        self.assertEqual((cells["both_fail"], cells["net"], cells["gain_pp"]), (1, 1, 20))
        with self.assertRaises(ValueError):
            o.cells(np.zeros(5, bool), h, r)

    def test_every_split_explicitly(self):
        n = 4
        for k in range(1, n):
            mat = c.split_kernel(n, k)
            subs = list(combinations(range(n), k))
            for i, j in product(range(n+1), repeat=2):
                vals = []
                for a, b in product(subs, repeat=2):
                    ai, bj = sum(x < i for x in a), sum(x < j for x in b)
                    vals.append(np.sign(ai-bj)*((i-ai)-(j-bj))/(n-k))
                self.assertAlmostEqual(mat[i, j], np.mean(vals))
        for k in (0, n):
            with self.assertRaises(ValueError):
                c.split_kernel(n, k)

    def test_population_bounds_integrated_over_panel_noise(self):
        # Exact expectation under two different parent risks, including null and perfect separation.
        n = 5
        mats = c.kernels(n, [1, 2, 3, 4])

        def pmf(p):
            return np.array([comb(n, x)*p**x*(1-p)**(n-x) for x in range(n+1)])

        for a, b in product((0, .1, .37, .95, 1), repeat=2):
            vals = {name: pmf(a) @ mat @ pmf(b) for name, mat in mats.items()}
            self.assertAlmostEqual(vals["den"], a*(1-b)+b*(1-a))
            self.assertLessEqual(abs(a-b), vals["upper"]+1e-12)
            for k in range(1, n):
                self.assertLessEqual(vals[f"split{k}"], abs(a-b)+1e-12)
                self.assertGreaterEqual(vals[f"split{k}"], -1e-12)

    def test_bootstrap_duplicates_tied_counts_and_diagonal(self):
        counts = np.array([1, 2, 2, 4])
        mat = c.split_kernel(4, 3)
        self.assertLess(mat[2, 2], 0)
        for selected in ([0, 1, 2, 3], [1, 1, 1, 3], [0, 1, 0, 2]):
            hist = np.bincount(counts[selected], minlength=5)
            brute = [mat[counts[x], counts[y]] for x, y in permutations(selected, 2)]
            self.assertAlmostEqual(c.off_diagonal(hist, mat), np.mean(brute))

    def test_auroc_and_expected_savings_include_score_ties(self):
        score = np.array([.1, .1, .4, .6, .6])
        q = np.array([0., 1., 0., 1., 1.])
        for selected in ([0, 1, 2, 3, 4], [0, 2, 2, 4, 4], [0, 1, 1, 0, 0]):
            weight = np.bincount(selected, minlength=len(q))[None, :]
            t = c.rank_numerator(score, q, weight)[0]
            y = q[selected]
            den = 2*y.sum()*(len(y)-y.sum())/(len(y)*(len(y)-1))
            self.assertAlmostEqual(.5+t/(2*den), roc_auc_score(y, score[selected]))
            gains = []
            for i, j in combinations(selected, 2):
                uniform = (q[i]+q[j])/2
                chosen = q[i] if score[i] < score[j] else q[j] if score[j] < score[i] else uniform
                gains.append(uniform-chosen)
            self.assertAlmostEqual(t/2, np.mean(gains))

    def test_sibling_digits_and_shared_resampling(self):
        self.assertEqual(c.failure_count("0000000000000001", 0), 1)
        self.assertEqual(c.failure_count("0000000000000001", 1), 15)
        for token in ("1", "1"*15+"x", "1"*17):
            with self.assertRaises(ValueError):
                c.failure_count(token, 1)
        w = c.bootstrap_weights(np.random.default_rng(123), 5, 7)
        np.testing.assert_array_equal(w[0], np.ones(5))
        np.testing.assert_array_equal(w.sum(axis=1), np.full(8, 5))
        with self.assertRaises(ValueError):
            c.estimate(np.zeros(5, int), {}, w, c.kernels(16, [15]))


if __name__ == "__main__":
    unittest.main()
