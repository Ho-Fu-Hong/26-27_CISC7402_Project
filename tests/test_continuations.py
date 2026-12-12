"""Check conditional disagreement, continuation timing and no reuse of the original outcome."""
import itertools
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from scripts.mnist_continuations import G, OUT, branch, checks
from scripts.mnist_continuations_report import analyze, disagreement, panel, rank, rates
from scripts.mnist_fresh import read


class ContinuationTests(unittest.TestCase):
    def test_protocol(self):
        checks()

    def test_disagreement_matches_explicit_pairs(self):
        samples = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0], [1, 1, 1]])
        for indices in [[0, 1, 2, 3], [0, 0, 1, 2]]:
            selected = samples[indices]
            weights = np.bincount(indices, minlength=4)[None, :]
            same, other = rates(samples.sum(axis=1, keepdims=True), 3, weights)
            within = [a != b for row in selected for a, b in itertools.combinations(row, 2)]
            across = [a != b for left, right in itertools.combinations(selected, 2)
                      for a, b in itertools.product(left, right)]
            self.assertAlmostEqual(float(same[0, 0]), np.mean(within))
            self.assertAlmostEqual(float(other[0, 0]), np.mean(across))

    def test_common_parent_draws_and_deterministic_outcomes(self):
        siblings = np.repeat(np.array([0, 1, 0, 1])[:, None, None], 4, axis=2)
        siblings = np.repeat(siblings, 2, axis=1)
        same, across, fraction = disagreement(siblings, np.zeros(4), 0, 1)
        np.testing.assert_array_equal(same, 0)
        np.testing.assert_array_equal(fraction, 0)
        np.testing.assert_allclose(across, 2 / 3)
        siblings[::2, :, :2] = 1
        siblings[1::2, :, :1] = 0
        for samples in disagreement(siblings, np.zeros(4), 100, 24):
            np.testing.assert_array_equal(samples[:, 0], samples[:, 1])
        with self.assertRaises(ValueError):
            disagreement(np.zeros_like(siblings), np.zeros(4), 0, 24)

    def test_branch_starts_with_fresh_step_noise(self):
        class Zero(nn.Module):
            def forward(self, x, t, y):
                self.last_index = int(t[0])
                return torch.zeros_like(x)

        net = Zero()
        d = SimpleNamespace(T=2, betas=torch.tensor([0.01, 0.04]), sqrt_1m_abar=torch.ones(2),
                            alphas=torch.tensor([0.99, 0.96]), device=torch.device("cpu"))
        judge = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
        mean = torch.zeros((2, 1, 28, 28))
        images, _ = branch((net, judge, judge), d, mean, [1, 2], 1, 12)
        expected = torch.randn((2 * G, 1, 28, 28), generator=torch.Generator().manual_seed(12))
        expected = (expected * 0.2 / d.alphas[0].sqrt()).clamp(-1, 1)
        np.testing.assert_allclose(images, expected.numpy().reshape(images.shape), atol=1e-7)
        self.assertEqual(net.last_index, 0)

    def test_original_is_not_a_sibling(self):
        digits = np.array([0, 0, 1, 1])
        original = np.array([0, 1, 0, 0], dtype=bool)
        siblings = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 1], [1, 1, 0, 0]])
        scores = np.ones((4, 2))
        a, rows = rank(original, siblings, scores, digits)
        b, _ = rank(~original, siblings, scores, digits)
        self.assertEqual(a["all"], 1)
        self.assertEqual(b["all"], 0)
        self.assertEqual(a["rho"], b["rho"])
        self.assertEqual(a["all_digits"], 1)
        self.assertIsNone(rows[1]["first"])

    def test_published_disagreements_and_intervals(self):
        for split in ("smoke", "evaluation"):
            published = read(OUT / f"{split}_summary.json")
            recomputed = analyze(split)
            for judge in ("lenet", "resnet"):
                digits, original, siblings, _ = panel(split, judge)
                observed = published[judge]
                rebuilt = recomputed[judge]
                for j, point in enumerate(observed["checkpoints"]):
                    risks = siblings[:, j]
                    pairs = [np.mean(risks[:, a] != risks[:, b])
                             for a, b in itertools.combinations(range(risks.shape[1]), 2)]
                    self.assertAlmostEqual(np.mean(pairs), point["same"]["value"])
                    self.assertEqual(sum(r["n"] for r in point["digits"]), len(digits))
                    self.assertEqual(point["ranking"]["wrong"], original.sum())
                    row = rebuilt["checkpoints"][j]
                    for key in ("same", "across", "remaining"):
                        for field in ("low", "value", "high"):
                            self.assertAlmostEqual(point[key][field], row[key][field])
                    for key, value in point["ranking"].items():
                        self.assertAlmostEqual(row["ranking"][key], value)
                for key, value in observed["early_minus_late"].items():
                    self.assertAlmostEqual(rebuilt["early_minus_late"][key], value)
