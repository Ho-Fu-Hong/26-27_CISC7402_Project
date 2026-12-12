"""Check paired resampling against direct ranks and the archived 201-step benchmark."""
import csv
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.mnist_fresh import OUT as PRIOR, read
from scripts.mnist_matched_metrics import auc_draws, bounds, fit_probes, selection, warning
from scripts.mnist_robustness import GRID, P


class MatchedMetricsTests(unittest.TestCase):
    def test_ties_and_resampled_ranks(self):
        scores = np.array([1, 1, 2, 3, 3, 4, 2, 1, 0, 1], float)
        digits = np.repeat([0, 1, 2], [4, 4, 2])
        bad = np.array([True, False, True, False] * 2 + [False, False])
        runs, eligible = auc_draws(np.column_stack([scores, -scores]), digits, bad, 12)
        self.assertEqual(eligible, 2)
        rng = np.random.default_rng(P["bootstrap_seed"])
        direct = []
        for digit in [0, 1]:
            pos = np.flatnonzero((digits == digit) & bad)
            neg = np.flatnonzero((digits == digit) & ~bad)
            pairs = np.column_stack([rng.choice(pos, (12, 2)), rng.choice(neg, (12, 2))])
            direct.append([roc_auc_score(bad[idx], scores[idx]) for idx in pairs])
        np.testing.assert_allclose(runs[1:, 0], np.mean(direct, axis=0))
        np.testing.assert_allclose(runs.sum(1), 1)

    def test_fresh_held_out_intervals(self):
        with (PRIOR / "labels.csv").open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["cohort"] == "A"]
        auc, used = auc_draws(np.array([[float(r["hal_201"])] for r in rows]),
                              np.array([int(r["digit"]) for r in rows]),
                              np.array([r["wrong"] == "1" for r in rows]), P["bootstrap_repeats"])
        prior = read(PRIOR / "hal.json")["A"]
        self.assertEqual(used, prior["eligible_digits"])
        np.testing.assert_allclose(auc[0, 0], prior["auc_201"])
        np.testing.assert_allclose(bounds(auc[1:, 0]), prior["pointwise_95"])

    def test_invalid_windows_never_trigger(self):
        draws = np.full((5, len(GRID)), 0.5)
        draws[:, 0] = np.nan
        draws[:, 1] = 0.8
        self.assertIsNone(warning(draws)[0])
        draws[:, 2] = 0.8
        self.assertEqual(warning(draws)[0], int(GRID[1]))

    def test_expected_gain_and_overlap(self):
        with self.assertRaises(ValueError):
            fit_probes({"seeds": [2]}, {"seeds": [2]})
        seeds = np.arange(8)
        result = selection(seeds, np.zeros(8), np.tile([0., 1.], 4), seeds % 2 == 1, 100)
        self.assertEqual(result["expected_low"], 50)
        self.assertEqual(result["expected_high"], 50)
        self.assertEqual(result["selected_wrong"], 0)
        self.assertEqual(result["random_wrong"], result["net"])
