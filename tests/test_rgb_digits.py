"""Offline checks for the paired MNIST controls. No model training or downloads."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import TensorDataset

from scripts import proposal
from src.config import DiffusionConfig, MNIST_RGB
from src.data import RGBDigits
from src.diffusion import Diffusion
from src.models import ConditionalUNet, LeNet5, RGBDigitJudge, digit_intensity
from src.proposal_measurements import measure


class RGBTests(unittest.TestCase):
    def test_color_is_fixed_and_invertible(self):
        gray = torch.arange(28 * 28).reshape(1, 1, 28, 28).remainder(256).float() / 127.5 - 1
        source = TensorDataset(gray.repeat(10, 1, 1, 1), torch.arange(10))
        source.targets = source.tensors[1]
        rgb = RGBDigits(source, False, True)
        color = RGBDigits(source, True, True)
        self.assertTrue(torch.equal(rgb[2][0], gray[0].expand(3, -1, -1)))
        self.assertFalse(torch.equal(color[2][0], color[3][0]))
        self.assertTrue(torch.equal(color.colors, RGBDigits(source, True, True).colors))
        self.assertFalse(torch.equal(color.colors, RGBDigits(source, True, False).colors))
        images = torch.stack([color[i][0] for i in range(10)])
        self.assertTrue(torch.equal(digit_intensity(images), source.tensors[0]))
        self.assertTrue((images[:, :, 0, 0] == -1).all())
        ref = dict(confidence_floor=[0.5]*10, fragment_area_floor=[2]*10)
        net = LeNet5().eval()
        original = measure(net, source.tensors[0], source.targets, ref)
        restored = measure(RGBDigitJudge(net), images, source.targets, ref)
        for left, right in zip(original, restored):
            np.testing.assert_array_equal(left, right)

    def test_cli_without_cloning(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        for name in MNIST_RGB:
            dc = DiffusionConfig(dataset=name, base_channels=8, timesteps=12)
            networks = (ConditionalUNet.from_config(dc), RGBDigitJudge(LeNet5()), Diffusion(dc, "cpu"))
            ref = dict(confidence_floor=[0.5]*10, fragment_area_floor=[2]*10, speciation_reverse_step=None)
            with (
                self.subTest(dataset=name),
                TemporaryDirectory(dir=Path.cwd()) as tmp,
                patch("sys.argv", ["proposal", "--dataset", name, "--smoke", "--out", tmp]),
                patch("scripts.proposal.device", return_value=torch.device("cpu")),
                patch("scripts.proposal.training", return_value=networks),
                patch("scripts.proposal.reference", return_value=ref),
                patch("scripts.proposal.continue_clones") as forks,
            ):
                proposal.main()
                forks.assert_not_called()
                folder = Path(tmp)
                protocol = json.loads((folder / "protocol.json").read_text())
                self.assertEqual(protocol["clone_steps"], [])
                self.assertFalse((folder / "clones").exists())
                self.assertNotIn("clone", (folder / "curves.csv").read_text())
                self.assertTrue((folder / "fragmented_stroke.png").is_file())
                with np.load(folder / "parents/0000000.npz") as data:
                    self.assertNotIn("states", data.files)
                    self.assertEqual(data["images"].shape, (16, 28, 28, 3))
                    self.assertEqual(data["labels"].shape, (16, 3))
