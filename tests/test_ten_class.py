"""Synthetic fixtures for within-pool selection and matched review scoring."""

import unittest

import numpy as np

from results.cifar10_pilot.ten_class import choose, summarize


class TenClassTests(unittest.TestCase):
    def test_nearest_rival_and_first_tie(self):
        errors = np.array([[10., 1., 1.], [3., 1., 5.], [6., 2., 4.]])
        winner, margins = choose(errors, 1)
        self.assertEqual(margins, [0., 2., 2.])
        self.assertEqual(winner, 1)
        errors[1, 0] = np.nan
        with self.assertRaises(ValueError):
            choose(errors, 1)

    def test_reused_choice_and_real_reference(self):
        def row(group, a, b, first=False, selected=False):
            return dict(requested="cat", group=group, first=first, selected=selected,
                        kind="generated" if first or selected else "real", A=a, B=b, confidence=0.5)

        rows = [row(0, "cat", "cat", True, True), row(1, "cat", "dog", True),
                row(1, "cat", "cat", selected=True), row(None, "dog", "dog")]
        total = summarize(rows, ["A", "B"], ["cat"])["total"]
        self.assertEqual(total["first"]["n"], 2)
        self.assertEqual(total["first"]["disagree"], 1)
        self.assertEqual(total["real"]["wrong"], 1)
        self.assertEqual(total["selected"]["correct"], 2)
        self.assertEqual(total["net"], 1)
        self.assertEqual(total["unchanged"], 1)
        with self.assertRaises(ValueError):
            summarize(rows[:2] + rows[3:], ["A"], ["cat"])
