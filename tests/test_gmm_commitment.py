"""Check commitment timing with reversals, terminal failures and unobserved crossings."""
import csv
import unittest

import numpy as np

from scripts.gmm_commitment import CUT, OUT, crossings, half_step


class CommitmentTests(unittest.TestCase):
    def test_crossing_can_be_lost_or_reversed(self):
        odds = np.array([[0, 4, -4, 0, 4], [4, 0, -4, CUT, 4], [4, 4, 4, 0, 4], [4, 4, 4, 4, 0]])
        first, persistent, switched, _ = crossings(odds)
        np.testing.assert_array_equal(first, [2, 1, 1, 4, 1])
        np.testing.assert_array_equal(persistent, [2, 3, 3, 4, 4])
        np.testing.assert_array_equal(switched, [False, False, True, False, False])
        self.assertIsNone(half_step(np.array([0, 1, 2]), 5))

    def test_curves_include_unresolved_paths(self):
        with (OUT / "curves.csv").open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        for group in ("analytic", "learned", "learned_gap", "learned_outside"):
            series = [r for r in rows if r["group"] == group]
            self.assertEqual([int(r["reverse_step"]) for r in series], list(range(1, 101)))
            for key in ("seen", "persistent"):
                self.assertTrue((np.diff([int(r[key]) for r in series]) >= 0).all())
            for row in series:
                self.assertTrue(0 <= int(row["persistent"]) <= int(row["current"]) <= int(row["seen"]) <= int(row["n"]))
        for i in range(100):
            step = {r["group"]: r for r in rows if int(r["reverse_step"]) == i + 1}
            for k in ("n", "seen", "current", "persistent"):
                self.assertEqual(int(step["learned"][k]), int(step["learned_gap"][k]) + int(step["learned_outside"][k]))
