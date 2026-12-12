"""Check the accounting, target-only shortcut, independent choices and paired uncertainty."""
import unittest

import numpy as np
import torch
from torch import nn

from scripts.mnist_budget import B, P, Q, DC, POLICIES, prefix, read_rows, select, suffix, validate_plan
from scripts.mnist_budget_report import analyze, bootstrap, verify_outcomes
from scripts.mnist_robustness_sample import record
from src.diffusion import Diffusion


class BudgetTests(unittest.TestCase):
    def test_calls_per_retained_output(self):
        validate_plan()
        self.assertEqual({500 + step + 2 * extra for step, extra in B["policies"].values()}, {781})
        self.assertEqual(B["policies"]["margin"][1], 10 * Q["repeats"] * len(Q["noise_steps"]))

    def test_resume_and_target_only(self):
        class Net(nn.Module):
            def forward(self, x, t, y):
                return x * 0.01 + y[:, None, None, None] * 0.001

        y = np.arange(10)
        seeds = y + B["smoke"][0]
        d = Diffusion(DC, torch.device("cpu"))
        judge = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
        models = Net(), judge, judge
        partial = prefix(models[0], d, seeds, y, smoke=True)
        resumed = suffix(models, d, partial)
        plain = record(models, d, seeds, y, measure=False)
        np.testing.assert_array_equal(resumed["images"], plain)
        self.assertEqual(P["timesteps"], 500)

    def test_one_score_cannot_affect_another_choice(self):
        sample = dict(seeds=np.arange(20), digits=np.arange(20) % 10)
        for name in POLICIES:
            sample[name] = np.arange(20)
        before = select(sample)[2]
        sample["target"] = -sample["target"]
        after = select(sample)[2]
        np.testing.assert_array_equal(before["target"], 1 - after["target"])
        for name in ("margin", "rms", "hal", "random"):
            np.testing.assert_array_equal(before[name], after[name])

    def test_identical_models_do_not_shrink_interval(self):
        x = np.array([[[0.5], [-0.5], [0], [0.5]]])
        digits = np.array([0, 0, 1, 1])
        one = bootstrap(x, digits, 200, 2)
        many = bootstrap(np.repeat(x, 3, axis=0), digits, 200, 2)
        np.testing.assert_array_equal(one, many)

    def test_published_smoke(self):
        digits, picks, errors = verify_outcomes("smoke")
        self.assertEqual(len(digits), 50)
        self.assertEqual(set(picks), {"random", *POLICIES})
        self.assertEqual(errors["lenet"].shape, (1, 50, 2))

    def test_frozen_choices_and_published_contrasts(self):
        saved = read_rows("effects")
        rebuilt = analyze()
        self.assertEqual(len(saved), 32)
        self.assertEqual(len(rebuilt), len(saved))
        for row, expected in zip(rebuilt, saved):
            self.assertEqual(row.keys(), expected.keys())
            for key, value in row.items():
                if isinstance(value, str):
                    self.assertEqual(value, expected[key])
                else:
                    self.assertAlmostEqual(value, float(expected[key]), places=9)
            self.assertEqual(row["net"], row["gains"] - row["losses"])
            self.assertEqual(row["net"], row["random_wrong"] - row["wrong"])
