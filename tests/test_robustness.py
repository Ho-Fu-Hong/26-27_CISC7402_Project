"""Small CPU-only checks for validation selection and matched trajectories."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from scripts.mnist_robustness import DC, GRID, P
from scripts.mnist_robustness_sample import fragment_area, outcome_masks, record
from src.diffusion import Diffusion
from src.train import train_classifier


class MatchedStudyTests(unittest.TestCase):
    def test_best_epoch_survives_later_updates_and_ties(self):
        tiny = TensorDataset(torch.tensor([[1.], [-1.]]), torch.tensor([0, 1]))
        observed = []

        def validation(model, *_):
            observed.append(model.weight.detach().clone())
            return [0.9, 0.9, 0.8][len(observed) - 1]

        with patch("src.train.get_subsets", return_value=(tiny, tiny, None)) as split, \
             patch.dict("src.train.CLASSIFIERS", tiny=lambda: nn.Linear(1, 2)), \
             patch("src.train.accuracy", side_effect=validation):
            judge, metrics = train_classifier("tiny", "cpu", epochs=3, batch_size=2, evaluate_test=False)
        split.assert_called_once_with(include_test=False)
        self.assertEqual(metrics["best_epoch"], 1)
        self.assertEqual(metrics["val_acc"], 0.9)
        self.assertNotIn("test_acc", metrics)
        self.assertFalse(torch.equal(observed[0], observed[-1]))
        torch.testing.assert_close(judge.weight, observed[0])

    def test_auxiliary_draws_do_not_change_samples(self):
        class Dummy(nn.Module):
            def forward(self, x, t, y, return_features=False):
                eps = x * 0.01 + y[:, None, None, None] * 0.001
                return (eps, x.mean((2, 3))) if return_features else eps

        judge = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
        models = (Dummy(), judge, judge)
        diffusion = Diffusion(DC, torch.device("cpu"))
        seeds, y = np.arange(3) + P["smoke"]["first_seed"], np.arange(3)
        data = record(models, diffusion, seeds, y)
        plain = record(models, diffusion, seeds, y, measure=False)
        np.testing.assert_array_equal(data["images"], plain)
        np.testing.assert_array_equal(data["lenet_pred"], data["resnet_pred"])
        self.assertTrue(np.isnan(data["hal"][:, 0]).all())
        self.assertTrue(np.isfinite(data["hal"][:, 1:]).all())
        self.assertEqual(data["features"].shape[1], len(GRID))

    def test_label_overlap_and_diagonal_connectivity(self):
        self.assertEqual(fragment_area(np.eye(4)), 0)
        data = dict(digits=np.zeros(3, int), lenet_pred=np.array([0, 1, 0]),
                    resnet_pred=np.array([1, 1, 0]), lenet_p=np.array([0.1, 0.1, 1.0]),
                    area=np.array([3, 3, 2]))
        labels = outcome_masks(data)
        np.testing.assert_array_equal(labels["fragment"], [True, False, False])
        np.testing.assert_array_equal(labels["reject"], [True, True, False])
        np.testing.assert_array_equal(labels["second_judge"], [True, True, False])
