"""CPU invariants for comparing all candidate labels and isolating after-the-fact measurements."""
import unittest

import numpy as np
import torch
from torch import nn

from scripts.mnist_preview_check import STEPS, final_diagnostic, replay_prefix
from scripts.mnist_robustness import DC, GRID
from scripts.mnist_robustness_sample import record
from src.diffusion import Diffusion
from src.diffusion_classifier import class_errors, competition


class Denoiser(nn.Module):
    def forward(self, x, t, y, return_features=False):
        eps = x * 0.5 + y[:, None, None, None] * 0.001
        return (eps, x.mean((2, 3))) if return_features else eps


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.model = Denoiser()
        self.d = Diffusion(DC, torch.device("cpu"))
        self.seeds = np.array([12, 13, 14])
        self.digits = np.array([1, 2, 3])

    def test_rival_excludes_target_and_sign_means_higher_risk(self):
        errors = np.array([[0.1, 0.4, 0.8], [2., 1., 0.4]])
        target, margin, other = competition(errors, np.array([0, 1]))
        np.testing.assert_allclose(target, [0.1, 1.0])
        np.testing.assert_allclose(margin, [-0.3, 0.6])
        np.testing.assert_array_equal(other, [1, 2])

    def test_corruptions_are_keyed_by_seed_across_batch_sizes(self):
        pixels = np.arange(3 * 784, dtype=np.uint8).reshape(3, 28, 28)
        args = self.model, self.d, pixels, self.seeds, [100, 250], 2
        np.testing.assert_allclose(class_errors(*args, 1, 7402), class_errors(*args, 3, 7402), rtol=1e-6)

    def test_prefix_matches_full_observer_and_final_control_is_separate(self):
        judge = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
        args = self.d, self.seeds, self.digits
        previews = replay_prefix(self.model, judge, *args)
        full = record((self.model, judge, judge), *args)
        for step, preview in zip(STEPS, previews):
            index = list(GRID).index(step)
            for name in ("hal", "rms", "preview"):
                np.testing.assert_array_equal(preview[name], full[name][:, index])
        one = final_diagnostic(self.model, *args, full["images"])
        two = final_diagnostic(self.model, *args, full["images"])
        np.testing.assert_array_equal(one, two)
        self.assertTrue(np.isfinite(one).all())
