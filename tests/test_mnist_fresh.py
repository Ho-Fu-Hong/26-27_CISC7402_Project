"""Small deterministic checks for the frozen MNIST follow-up."""
import unittest

import numpy as np

from scripts.mnist_fresh import GRID, P, TEST, check
from scripts.mnist_pair_selection import choose, counts, paired_bootstrap, replay


def fixture():
    y = np.tile([0, 1], 4)
    hal = np.zeros((len(y), P["timesteps"]))
    hal[:, P["primary_step"] - 1] = [2, 3, 1, 1, 1, 2, 3, 4]
    return dict(digits=y, hal=hal, pred=np.array([1, 0, 0, 1, 0, 1, 1, 0]), seeds=100 + np.arange(len(y)))


class FreshTests(unittest.TestCase):
    def test_seed_blocks_and_grid(self):
        seeds = []
        for name, (first, count) in P["cohorts"].items():
            seeds.extend(range(first, first + count))
            if name in TEST:
                self.assertEqual(count, 1000)
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertEqual(len(GRID), 21)
        self.assertIn(P["primary_step"], GRID)
        self.assertEqual(P["timesteps"] - P["primary_step"], 299)

    def test_undefined_warmup(self):
        first, count = P["cohorts"]["smoke"]
        data = dict(seeds=first + np.arange(count), digits=np.arange(count) % 10,
                    images=np.zeros((count, 28, 28)), hal=np.zeros((count, P["timesteps"])),
                    pred=np.zeros(count), probability=np.ones(count), strength=np.ones((count, len(GRID))))
        with self.assertRaisesRegex(ValueError, "window"):
            check(data, "smoke")
        data["hal"][:, :P["window"] - 1] = np.nan
        check(data, "smoke")

    def test_pair_membership_and_decision(self):
        data = fixture()
        pairs = replay(data, 0)
        np.testing.assert_array_equal(pairs["seed_a"], [100, 104, 101, 105])
        np.testing.assert_array_equal(pairs["seed_b"], [102, 106, 103, 107])
        np.testing.assert_array_equal(pairs["hal_seed"], [102, 104, 103, 105])
        self.assertEqual(counts(pairs)["hal_wrong"], 0)
        self.assertEqual(counts(pairs)["uniform_expected_wrong"], 2)
        self.assertEqual(paired_bootstrap(pairs)["expected_reduction_pp_95"], [50, 50])

    def test_no_access_to_final_labels_or_suffix_even_for_ties(self):
        data = fixture()
        data["hal"][:] = 1
        original = replay(data, 1)
        data["pred"] = 1 - data["pred"]
        data["hal"][:, P["primary_step"]:] = np.nan
        changed = replay({k: v[::-1] for k, v in data.items()}, 1)
        self.assertEqual(counts(original)["ties"], 4)
        for k in ("hal_seed", "random_seed"):
            np.testing.assert_array_equal(original[k], changed[k])

    def test_malformed_pools(self):
        for seeds, digits, hal in (([1, 1], [0, 0], [1, 2]),
                                   ([1, 2], [0, 1], [1, 2]),
                                   ([1, 2], [1, 1], [1, np.nan])):
            with self.assertRaises(ValueError):
                choose(np.array(seeds), np.array(digits), np.array(hal), 0)

    def test_net_and_oracle(self):
        data = fixture()
        data["pred"] = np.array([1, 0, 1, 1, 0, 1, 0, 0])
        result = counts(replay(data, 0))
        self.assertEqual(result["oracle_wrong"], 1)
        self.assertEqual(result["net"], result["random_wrong"] - result["hal_wrong"])
        self.assertEqual(result["gains"] - result["losses"], result["net"])


if __name__ == "__main__":
    unittest.main()
