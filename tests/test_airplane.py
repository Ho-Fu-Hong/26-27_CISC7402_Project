"""CPU tests for locked cohorts, masking and outcome accounting."""
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from scripts import airplane_sample as sample, airplane_review as review
from scripts.airplane_report import interval, paired


class AirplaneTest(unittest.TestCase):
    def test_seeds_and_controls(self):
        val = sample.layout("validation")
        self.assertEqual(sum(map(len, val.values())), 360)
        self.assertEqual(len(val), 9)
        key = set(val[sample.REF][:32])
        self.assertEqual(len(key), 32)
        self.assertTrue(all(set(pairs[:32]) == key for pairs in val.values()))
        for choice, total in [((5000, 3), 480), ((10000, 5.5), 416)]:
            with patch.object(sample, "chosen", return_value=choice):
                control = sample.layout("confirmation")
                self.assertEqual(control[sample.REF], control[choice])
                self.assertEqual(sum(map(len, control.values())), total)
                self.assertEqual(control[(0, choice[1])][:64], control[choice][:64])
                self.assertFalse(set(s for s, _ in val[sample.REF]) &
                                 set(s for s, _ in control[sample.REF]))

    def test_mask_decode_roundtrip(self):
        pixels = np.random.default_rng(11).integers(0, 256, (32, 32, 32, 3), dtype=np.uint8)
        cache = sample.OUT.parent.parent / ".cache"
        cache.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=cache) as temp:
            folder = Path(temp)
            rows = [dict(arm="fixture", seed=i, target=i % 10) for i in range(len(pixels))]
            with (patch.object(review, "OUT", folder), patch.object(review, "LOCAL", folder),
                  patch.object(review, "verified_input", return_value=(rows, pixels))):
                index = review.packet("validation", create=True)
                text = "0123456789" * 3 + "\n?0\n"
                ballot = folder / "validation_ai.txt"
                ballot.write_text(text)
                decoded = review.decode("validation")
                self.assertEqual(decoded[index[30]]["visual"], "unrecognizable")
                self.assertEqual(decoded[index[31]]["visual"], "airplane")
                ballot.write_text(text[:-2])
                with self.assertRaises(ValueError):
                    review.decode("validation")

    def test_changes(self):
        def group(flags):
            return {i: dict(target=0, visual="airplane" if v else "unrecognizable")
                    for i, v in enumerate(flags)}
        a = group([False, True, False, True])
        b = group([True, False, True, True])
        self.assertEqual(paired(a, b), dict(n=4, gains=2, losses=1, ties=1, net=1, pp=25))
        self.assertEqual(interval(paired(a, a)), [0, 0])
        with self.assertRaises(ValueError):
            paired(a, group([True]))


if __name__ == "__main__":
    unittest.main()
