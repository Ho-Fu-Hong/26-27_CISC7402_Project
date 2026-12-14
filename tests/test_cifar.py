"""Small CPU checks with synthetic inputs. No dataset or checkpoint downloads."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import TensorDataset

from scripts import proposal
from scripts.self_recognition import check_clean
from src.config import DiffusionConfig
from src.data import rgb_test_split
from src.diffusion import Diffusion
from src.diffusion_classifier import class_errors
from src.models import ConditionalUNet, LeNet5, load_ddpm
from src.proposal_measurements import measure, outcomes


class SyntheticJudge(torch.nn.Module):
    def forward(self, images):
        return images[:, 0, 0, :10]


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @patch("src.data.load_cifar10")
    def test_disjoint_balanced_split(self, load):
        labels = np.tile(np.arange(10), 1000)
        load.return_value.targets = labels.tolist()
        calibration, test = rgb_test_split("cifar10")
        self.assertFalse(set(calibration.indices).intersection(test.indices))
        for subset in (calibration, test):
            np.testing.assert_array_equal(np.bincount(labels[subset.indices]), [500] * 10)
        self.assertEqual(test.indices, rgb_test_split("cifar10")[1].indices)

    @patch("src.data.load_svhn")
    def test_svhn_split_and_clean_images(self, load):
        labels = np.repeat(np.arange(10), np.arange(501, 511))
        load.return_value.labels = labels
        load.return_value.data = np.broadcast_to(np.array([1, 2, 3])[None, :, None, None],
                                                 (len(labels), 3, 32, 32))
        calibration, test = rgb_test_split("svhn")
        np.testing.assert_array_equal(np.bincount(labels[calibration.indices]), [500] * 10)
        np.testing.assert_array_equal(np.bincount(labels[test.indices]), np.arange(1, 11))
        self.assertFalse(set(calibration.indices).intersection(test.indices))
        self.assertEqual(outcomes("svhn"), ("classifier_reject", "wrong_digit"))

        def score(images, ids):
            self.assertEqual(images.shape, (10, 32, 32, 3))
            np.testing.assert_array_equal(images[0, 0, 0], [1, 2, 3])
            self.assertTrue(set(ids).issubset(test.indices))
            return -np.eye(10)[labels[ids]]

        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            self.assertEqual(check_clean(score, 1, 33, Path(tmp), "svhn")["accuracy"], 1)

    def test_cifar_outcomes(self):
        images = torch.zeros(3, 3, 32, 32)
        images[0, 0, 0, 0] = 1
        ref = dict(confidence_floor=[0.15] * 10, fragment_area_floor=None)
        labels, _, _, area = measure(SyntheticJudge(), images, torch.tensor([0, 0, 1]), ref)
        self.assertIsNone(area)
        np.testing.assert_array_equal(labels, [[False, False], [True, False], [True, True]])

    def test_archive_and_self_recognition(self):
        for name, shape, judge in (("cifar10", (32, 32, 3), SyntheticJudge()),
                                   ("svhn", (32, 32, 3), SyntheticJudge()),
                                   ("fashionmnist", (28, 28), LeNet5()), ("mnist", (28, 28), LeNet5())):
            with self.subTest(dataset=name):
                cfg = DiffusionConfig(dataset=name, timesteps=10, base_channels=8)
                model = ConditionalUNet.from_config(cfg).eval()
                d = Diffusion(cfg, "cpu")
                sample = d.sample(model, judge, torch.tensor([0, 1]), [10, 11])
                pixels = sample["images"].numpy()
                self.assertEqual(pixels.shape, (2, 5, *shape))
                errors = class_errors(model, d, pixels[:, 0], [10, 11], [2], 1, 2, 7402)
                self.assertEqual(errors.shape, (2, 10))
                self.assertTrue(np.isfinite(errors).all())

    def test_fashion_preview_resume(self):
        cfg = proposal.Protocol(dataset="fashionmnist", base=8, timesteps=5, train_steps=1,
                                per_digit=4, clone_per_digit=1, clones=2, clone_steps=(1, 3),
                                batch=40, window=2, bootstrap=3)
        images = torch.zeros(64, 1, 28, 28)
        labels = torch.arange(64) % 10
        data = TensorDataset(images, labels)
        ref = dict(confidence_floor=[0.4] * 10, fragment_area_floor=None, speciation_reverse_step=None)
        with (
            TemporaryDirectory(dir=Path.cwd()) as tmp,
            patch("scripts.proposal.device", return_value=torch.device("cpu")),
            patch("src.train.get_subsets", return_value=(data, data, data)) as load,
            patch("scripts.proposal.reference", return_value=ref),
        ):
            folder = Path(tmp)
            proposal.run(folder, cfg, preview_only=True)
            self.assertEqual(load.call_count, 2)
            self.assertTrue(all(args == ("fashionmnist",) for args, _ in load.call_args_list))
            self.assertFalse((folder / "completed.json").exists())
            preview = json.loads((folder / "preview.json").read_text())
            self.assertEqual(len(preview["predicted"]), 200)
            proposal.run(folder, cfg)
            self.assertEqual(load.call_count, 2)
            self.assertTrue((folder / "wrong_class.png").exists())
            self.assertNotIn("fragmented_stroke", (folder / "labels.csv").read_text())
            with np.load(folder / "parents/0000000.npz") as parent:
                self.assertFalse(set(parent["seeds"]).intersection(preview["seeds"]))

    def test_proposal(self):
        images = torch.zeros(64, 3, 32, 32)
        labels = torch.arange(64) % 10
        images[torch.arange(64), 0, 0, labels] = 1
        data = TensorDataset(images, labels)
        with (
            TemporaryDirectory(dir=Path.cwd()) as tmp,
            patch("scripts.proposal.device", return_value=torch.device("cpu")),
            patch("scripts.proposal.pretrained_judge", return_value=SyntheticJudge()),
            patch("scripts.proposal.rgb_test_split", return_value=(data, data)),
            patch("src.train.get_subsets", return_value=(data, data, data)),
            patch("src.proposal_measurements.get_subsets", return_value=(data, data, data)),
            patch("scripts.proposal.train_classifier") as train_classifier,
        ):
            folder = Path(tmp)
            cfg = proposal.Protocol(dataset="cifar10", base=8, train_steps=1, timesteps=4,
                                    per_digit=4, clone_per_digit=1, clones=2, clone_steps=(1, 3),
                                    window=2, batch=20, bootstrap=3)
            proposal.run(folder, cfg)
            train_classifier.assert_not_called()
            _, saved = load_ddpm(folder / "ddpm.pt", "cpu")
            self.assertEqual(saved.dataset, "cifar10")
            self.assertTrue((folder / "wrong_class.png").exists())
            self.assertNotIn("fragmented_stroke", (folder / "labels.csv").read_text())
            self.assertEqual(json.loads((folder / "judge_training.json").read_text())["steps"], 0)
            with np.load(folder / "parents/0000000.npz") as parent:
                self.assertEqual(parent["images"].shape, (20, 32, 32, 3))
                self.assertEqual(parent["states"].shape, (2, 10, 3, 32, 32))
            with np.load(folder / "clones/0000000.npz") as clones:
                self.assertEqual(clones["counts"].shape, (10, 2, 2))
            with self.assertRaisesRegex(ValueError, "another configuration"):
                proposal.run(folder, proposal.Protocol())
