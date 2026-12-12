"""Checks for clone restart indexing, fresh noise and matched AUC support."""
import unittest

import numpy as np
import torch
from torch import nn

from scripts.mnist_validation import RISK_DIRECTIONS, count_bad_continuations, summarize_cloning
from src.config import DiffusionConfig
from src.diffusion import Diffusion


class ZeroDenoiser(nn.Module):
    def forward(self, x, t, digits, return_features=False):
        return torch.zeros_like(x), x.mean(dim=(2, 3))


class SignJudge(nn.Module):
    def forward(self, x):
        sign = x[:, 0, 14, 14]
        return torch.stack((sign, -sign), dim=1)


class CloningTests(unittest.TestCase):
    def setUp(self):
        self.diffusion = Diffusion(DiffusionConfig(timesteps=21), torch.device("cpu"))
        self.model = ZeroDenoiser()
        self.digits = torch.zeros(3, dtype=torch.long)
        self.step = 10

    def test_captured_state_replays_the_original_suffix(self):
        seed = 20
        parent = self.diffusion.sample(
            self.model, self.digits, torch.Generator().manual_seed(seed), capture_step=self.step,
        )
        state = parent["captured_xt"]
        self.assertEqual(state.dtype, torch.float32)
        self.assertFalse(torch.equal(state, state.half().float()))

        replay_rng = torch.Generator().manual_seed(seed)
        # Advance past the initialization and the updates before the captured step.
        for _ in range(self.diffusion.T - self.step):
            torch.randn(state.shape, generator=replay_rng)
        replayed = self.diffusion.sample(
            self.model, self.digits, replay_rng, x_start=state, t_start=self.step,
        )
        torch.testing.assert_close(replayed["x0"], parent["x0"], rtol=0, atol=0)

    def test_clone_counts_use_fresh_noise_and_the_same_failure_rule(self):
        state = torch.zeros((len(self.digits), 1, 28, 28))
        judge = SignJudge()
        seed, clones = 170, 12
        counts = count_bad_continuations(
            self.model, judge, self.diffusion, state, self.digits, self.step, clones,
            torch.Generator().manual_seed(seed), None,
        )
        rng = torch.Generator().manual_seed(seed)
        expected = torch.zeros_like(self.digits)
        for _ in range(clones):
            image = self.diffusion.sample(self.model, self.digits, rng, x_start=state, t_start=self.step)["x0"]
            expected += image[:, 0, 14, 14] < 0
        torch.testing.assert_close(counts, expected, rtol=0, atol=0)
        self.assertTrue(bool(((counts > 0) & (counts < clones)).all()))
        self.assertEqual(torch.count_nonzero(state).item(), 0)

        strict = count_bad_continuations(
            self.model, judge, self.diffusion, state, self.digits, self.step, clones,
            torch.Generator().manual_seed(seed), 1.0,
        )
        torch.testing.assert_close(strict, torch.full_like(self.digits, clones))

    def test_each_auc_pair_uses_the_same_eligible_parent_labels(self):
        samples = {
            "clone_bad_count": np.array([4, 0, -1, 4, 0, -1]),
            "digit": np.array([0, 0, 0, 1, 1, 1]),
            "bad": np.array([True, False, True, True, False, False]),
            "p_requested": np.array([.2, .9, .3, .1, .8, .9]),
        }
        risk = np.array([1., 0., 5., 10., 9., 15.])
        for key, direction in RISK_DIRECTIONS.items():
            samples[key] = direction * risk[:, None]
        samples["hal"][3, 0] = np.nan

        comparison = summarize_cloning(np.array([10]), samples, 10, 4)

        self.assertEqual(comparison["parents"], 4)
        self.assertEqual(comparison["metrics"]["auc_classes"], 2)
        self.assertEqual(comparison["paired_comparisons"]["hal"]["cloning"]["auc_classes"], 1)
        for pair in comparison["paired_comparisons"].values():
            self.assertEqual(pair["signal"]["valid_samples"], pair["cloning"]["valid_samples"])
            self.assertEqual(pair["signal"]["auc_classes"], pair["cloning"]["auc_classes"])
            self.assertEqual(pair["signal"]["auc_within"], 1.0)
            self.assertEqual(pair["cloning"]["auc_within"], 1.0)
