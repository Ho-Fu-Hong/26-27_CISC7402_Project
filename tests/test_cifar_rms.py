"""Check CIFAR-10 retention math and the distinction between classifier and visual outcomes."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.cifar_rms_analysis import (CLASSES, DIRECT, LABELS, P, bootstrap, changes, collapse,
                                        effects, pick, pools, summary_table, vector)


class RgbRetentionTests(unittest.TestCase):
    def test_seed_panels_disjoint(self):
        seen = set()
        for phase in ("smoke", "validation", "confirmation"):
            start, count = P[phase]
            ids = set(range(start, start + count))
            self.assertFalse(seen & ids)
            seen.update(ids)
            self.assertEqual(count % P["sampling"]["batch"], 0)

    def test_common_blocks_and_ties(self):
        for k in (2, 4, 8):
            idx = pools(640, k)
            np.testing.assert_array_equal(np.sort(idx.ravel()), np.arange(640))
            np.testing.assert_array_equal(np.diff(idx, axis=1), 10)
            np.testing.assert_array_equal(idx.reshape(-1, 8), pools(640, 8))
            np.testing.assert_array_equal(pick(np.ones(640), idx), idx[:, 0])
            values = np.arange(640)[idx].mean(axis=1)
            np.testing.assert_array_equal(collapse(values, k), pools(640, 8).mean(axis=1))
        with self.assertRaises(ValueError):
            pools(90, 2)

    def test_online_risk_direction(self):
        rows = [dict(rms279=str(s), predicted="truck") for s in (0.1, 0.2)]
        np.testing.assert_array_equal(vector(rows, DIRECT), [0.1, 0.2])
        np.testing.assert_array_equal(vector(rows, "high279"), [-0.1, -0.2])
        with self.assertRaises(ValueError):
            vector([dict(rms279="nan")], DIRECT)

    def test_paired_comparison_and_counts(self):
        first = [0, 1, 0, 1, 0]
        kept = [1, 1, 1, 0, 0]
        self.assertEqual(changes(first, kept), {"gains": 2, "losses": 1, "net": 1})
        self.assertEqual(bootstrap(np.zeros(80)), dict(gain_pp=0, low=0, high=0))
        self.assertIsNone(bootstrap(np.zeros(10))["low"])

    @patch("scripts.cifar_rms_analysis.validate_lock", return_value=DIRECT)
    def test_total_cost_and_common_k_contrasts(self, _):
        start = P["confirmation"][0]
        success = (np.arange(160) // 10 % 8 == 7).astype(int)
        choices = [dict(k=k, direct=start + int(g[-1])) for k in P["pools"] for g in pools(160, k)]
        result = effects(success, choices, ["direct"])
        self.assertEqual([r["nfe"] for r in result], [1558, 2674, 4906])
        self.assertEqual([r["retained"] for r in result], [20, 20, 20])
        self.assertEqual(result[2]["vs_two"]["gain_pp"], 75)
        self.assertEqual(result[2]["vs_four"]["gain_pp"], 50)
        self.assertEqual(result[0]["vs_uniform"]["gain_pp"], 12.5)

    def test_unclear_is_distinct_from_clear_error(self):
        rows = [dict(target=CLASSES[2], predicted=CLASSES[2], confidence=0.9, visual=value)
                for value in (CLASSES[2], CLASSES[1], LABELS[-1], "disagreement")]
        data = summary_table(rows)[-1]
        self.assertEqual(data["visual_wrong"], 1)
        self.assertEqual(data["unclear"], 1)
        self.assertEqual(data["disagreement"], 1)
        self.assertEqual(data["confident_airbench_only"], 3)
        self.assertEqual(data["both"], 1)
