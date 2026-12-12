"""Checks for probe split isolation and paired validation scoring."""
import unittest

import numpy as np

from scripts.mnist_probe import check_run_pair, score_probe
from scripts.mnist_validation import RISK_DIRECTIONS


def example_samples():
    digits = np.repeat([0, 1], 4)
    bad = np.tile([False, True, False, True], 2)
    risk = np.where(bad, 2.0, -2.0)
    samples = {
        "steps": np.array([10, 0]),
        "features": np.broadcast_to(risk[:, None, None], (8, 2, 1)).copy(),
        "digit": digits,
        "predicted_digit": np.where(bad, 1 - digits, digits),
        "p_requested": np.where(bad, 0.1, 0.9),
        "clone_bad_count": np.where(bad, 4, 0),
    }
    for key, direction in RISK_DIRECTIONS.items():
        samples[key] = np.repeat((direction * risk)[:, None], 2, axis=1)
    return samples


class ProbeTests(unittest.TestCase):
    def test_fitting_uses_training_labels_and_excludes_missing_validation_scores(self):
        train, validation = example_samples(), example_samples()
        validation["hal"][0, 0] = np.nan
        validation["features"][4, 0] = np.nan
        cloning = {"t": 10, "clones_per_parent": 4}

        metrics, risks = score_probe(train, validation, None, cloning)
        early = metrics[0]
        self.assertTrue(early["fitted"])
        self.assertEqual(early["probe"]["auc_within"], 1.0)
        self.assertEqual(early["paired_comparisons"]["hal"]["probe"]["valid_samples"], 6)
        self.assertEqual(early["paired_comparisons"]["cloning"]["baseline"]["valid_samples"], 7)
        self.assertNotIn("cloning", metrics[1]["paired_comparisons"])
        self.assertFalse(metrics[1]["is_early"])

        validation["predicted_digit"] = 1 - validation["predicted_digit"]
        changed_metrics, changed_risks = score_probe(train, validation, None, cloning)
        np.testing.assert_array_equal(risks, changed_risks)
        self.assertEqual(changed_metrics[0]["probe"]["auc_within"], 0.0)

        validation["features"][-1, 0, 0] = 1e6
        _, changed_risks = score_probe(train, validation, None, cloning)
        np.testing.assert_array_equal(risks[:-1], changed_risks[:-1])

    def test_one_outcome_in_fitting_yields_missing_probe_scores(self):
        metrics, risks = score_probe(example_samples(), example_samples(), 1.0)
        self.assertTrue(np.isnan(risks).all())
        self.assertTrue(all(not row["fitted"] and row["probe"]["auc_within"] is None for row in metrics))

    def test_input_runs_must_use_different_trajectory_seeds_and_the_same_checkpoints(self):
        common = {"ddpm_checkpoint": {"sha256": "same"}, "judge_checkpoint": {"sha256": "same"}, "guidance": 0.0}
        train = {**common, "coverage": "generated_probe_train", "batch_seeds": {"0": {"trajectory": 2000}}}
        validation = {**common, "coverage": "generated_validation", "batch_seeds": {"0": {"trajectory": 1000}}}
        check_run_pair(train, validation, example_samples(), example_samples())

        with self.assertRaisesRegex(ValueError, "disjoint trajectory seeds"):
            check_run_pair(train, {**validation, "batch_seeds": train["batch_seeds"]},
                           example_samples(), example_samples())
        with self.assertRaisesRegex(ValueError, "same judge_checkpoint"):
            check_run_pair(train, {**validation, "judge_checkpoint": {"sha256": "different"}},
                           example_samples(), example_samples())
