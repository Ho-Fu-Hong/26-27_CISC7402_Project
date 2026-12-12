"""Check that sustained warning requires the same seeds at both steps."""
import unittest

from scripts.gmm_warning import AUC_FLOOR, CHECKPOINTS, TRAINING_SEEDS, evidence_by_pair


class HalWarningTests(unittest.TestCase):
    def test_both_checkpoints_must_pass_for_the_same_seed(self):
        runs = [{"training_seed": seed, "mlp_auc": [0.75] * len(CHECKPOINTS)} for seed in TRAINING_SEEDS]
        runs[0]["mlp_auc"][0] = AUC_FLOOR
        runs[1]["mlp_auc"][1] = None

        first, second, *_ = evidence_by_pair(runs)

        self.assertEqual(len(first["seeds_above_floor"]), 10)
        self.assertIs(first["qualifies"], False)
        self.assertEqual(len(second["seeds_above_floor"]), 11)
        self.assertIs(second["qualifies"], True)
        self.assertAlmostEqual(second["bonferroni_p"], 9 * 13 / 4096)


if __name__ == "__main__":
    unittest.main()
