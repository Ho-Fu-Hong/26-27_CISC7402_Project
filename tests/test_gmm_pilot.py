"""Checks for the analytic baseline and matched stochastic sampling."""
from dataclasses import replace
from math import log
import unittest

import numpy as np
import torch

from scripts.gmm_pilot import PilotConfig, ancestral_sample, exact_epsilon, summarize
from src.config import DiffusionConfig
from src.diffusion import Diffusion


class GaussianMixtureTests(unittest.TestCase):
    def test_analytic_prediction_matches_the_gradient_of_the_noisy_density(self):
        config = PilotConfig()
        points = torch.tensor([[-2., 0.3], [0., -0.4], [0.2, 0.1], [3., -1.]], dtype=torch.float64)
        points.requires_grad_()
        for alpha_bar in torch.tensor([0.03, 0.4, 0.98], dtype=points.dtype):
            centers = points.new_tensor([[-config.center_offset, 0], [config.center_offset, 0]])
            means = alpha_bar.sqrt() * centers
            variance = alpha_bar * config.cluster_std**2 + (1 - alpha_bar)
            gaussian = torch.distributions.Normal(means, variance.sqrt())
            log_density = torch.logsumexp(gaussian.log_prob(points[:, None]).sum(dim=2) - log(2), dim=1)
            score, = torch.autograd.grad(log_density.sum(), points)
            expected = -(1 - alpha_bar).sqrt() * score
            torch.testing.assert_close(exact_epsilon(points, alpha_bar, config), expected)

    def test_same_reverse_seed_replays_coordinates_and_causal_hal(self):
        config = replace(PilotConfig(), timesteps=12)
        diffusion = Diffusion(DiffusionConfig(timesteps=config.timesteps), torch.device("cpu"))
        initial = torch.tensor([[-1., 0.1], [1., -0.1]])

        def predict(x, alpha_bar):
            return exact_epsilon(x, alpha_bar, config)

        def sample(seed):
            return ancestral_sample(predict, initial, diffusion, torch.Generator().manual_seed(seed),
                                    config.hal_window)

        points, hal = sample(91)
        replay, replay_hal = sample(91)
        other, _ = sample(92)
        np.testing.assert_array_equal(points, replay)
        np.testing.assert_array_equal(hal, replay_hal)
        self.assertFalse(np.array_equal(points, other))
        self.assertTrue(np.isfinite(hal[:3]).all())
        self.assertTrue(np.isnan(hal[3:]).all())

    def test_no_gap_outcomes_leaves_auc_unavailable(self):
        config = replace(PilotConfig(), timesteps=2, hal_window=2)
        points = np.array([[-2., 0.], [2., 0.]])
        scores = np.array([[1., 2.], [np.nan, np.nan]])
        result = summarize(points, scores, config)
        self.assertEqual(result["gap_count"], 0)
        self.assertEqual(result["hal"], [{"t": 1, "count": 0, "auc": None}, {"t": 0, "count": 2, "auc": None}])


if __name__ == "__main__":
    unittest.main()
