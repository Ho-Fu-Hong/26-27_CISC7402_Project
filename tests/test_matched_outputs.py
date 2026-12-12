"""Independently audit the tracked, row-level tables without trained models or local archives."""
import csv
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.mnist_robustness import OUT, P, PLAN, SEEDS, read, sha
from scripts.mnist_robustness_sample import outcome_masks


def rows(stem):
    with (OUT / f"{stem}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def macro(scores, y, bad):
    return np.mean([roc_auc_score(bad[y == d], scores[y == d]) for d in range(10)
                    if np.unique(bad[y == d]).size == 2])


def array(records, key, dtype=float):
    return np.array([r[key] for r in records], dtype=dtype)


class OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = rows("step201")
        cls.rivals = rows("preview_scores")

    def test_evaluation_and_fit_seed_manifest(self):
        runs = []
        for seed in SEEDS:
            for split in ("fit", "evaluation"):
                info = read(OUT / f"seed{seed}_{split}.json")
                start, n = P[split]
                self.assertEqual([info["first"], info["last"]], [start, start + n - 1])
                self.assertEqual(info["protocol_sha256"], sha(PLAN))
                runs.append(info)
            for records in (self.points, self.rivals):
                items = [row for row in records if int(row["training_seed"]) == seed]
                np.testing.assert_array_equal(array(items, "seed", int), np.arange(start, start + n))
                np.testing.assert_array_equal(array(items, "digit", int), np.arange(n) % 10)
        for key in ("lenet_sha256", "resnet_sha256", "sampler_sha256", "reference_sha256"):
            self.assertEqual(len({r[key] for r in runs}), 1)
        self.assertEqual(len({r["ddpm_sha256"] for r in runs}), len(SEEDS))
        self.assertEqual(sha(OUT / "preview_protocol.json"), read(OUT / "preview_analysis.json")["preview_protocol_sha256"])

    def test_outcome_reconstruction_and_aucs(self):
        estimates, preview_auc = rows("estimates"), rows("preview_auc")
        for seed in SEEDS:
            data = [r for r in self.points if int(r["training_seed"]) == seed]
            rivals = [r for r in self.rivals if int(r["training_seed"]) == seed]
            y = array(data, "digit", int)
            labels = outcome_masks(dict(digits=y, lenet_pred=array(data, "lenet_pred", int),
                                        resnet_pred=array(data, "resnet_pred", int),
                                        lenet_p=array(data, "lenet_p", np.float32), area=array(data, "area", int)))
            for key in ("hal", "rms", "preview"):
                np.testing.assert_array_equal(array(data, key), array(rivals, key + "_201"))
            for endpoint, bad in labels.items():
                np.testing.assert_array_equal(bad, array(data, endpoint, int))
            for row in estimates:
                if int(row["training_seed"]) != seed:
                    continue
                bad = labels[row["outcome"]]
                self.assertEqual(int(bad.sum()), int(row["failures"]))
                self.assertAlmostEqual(float(row["auc_201"]), macro(array(data, row["method"]), y, bad))
            for row in preview_auc:
                if int(row["training_seed"]) != seed:
                    continue
                bad = labels["wrong" if row["judge"] == "lenet" else "second_judge"]
                method = row["method"] if row["method"] != "external" else "preview"
                key = method if row["step"] == "final" else method + "_" + row["step"]
                self.assertAlmostEqual(float(row["auc"]), macro(array(rivals, key), y, bad))

    def test_uniform_and_seeded_policy_counts(self):
        policies = rows("policy") + rows("preview_policy")
        for seed in SEEDS:
            data = [r for r in self.points if int(r["training_seed"]) == seed]
            rivals = [r for r in self.rivals if int(r["training_seed"]) == seed]
            for row in policies:
                if int(row["training_seed"]) != seed:
                    continue
                if "judge" in row:
                    endpoint = "wrong" if row["judge"] == "lenet" else "second_judge"
                    scores = array(rivals, "margin_" + row["step"])
                else:
                    endpoint, scores = row["outcome"], array(data, row["method"])
                errors = array(data, endpoint, int)
                # Rows cycle through digits and pair consecutive cycles separately per digit.
                risk = scores.reshape(-1, 10).T.reshape(-1, 2)
                pairs = errors.reshape(-1, 10).T.reshape(-1, 2)
                idx = np.arange(len(pairs))
                ties = np.random.default_rng(P["tie_seed"]).integers(2, size=len(idx))
                choice = np.where(risk[:, 0] == risk[:, 1], ties, np.argmin(risk, axis=1))
                random = np.random.default_rng(P["selection_seed"]).integers(2, size=len(idx))
                mistakes = pairs[idx, choice]
                saved = pairs[idx, random] - mistakes
                self.assertEqual(int(row["selected_wrong"]), int(mistakes.sum()))
                self.assertEqual(int(row["gains"]), int((saved > 0).sum()))
                self.assertEqual(int(row["losses"]), int((saved < 0).sum()))
                self.assertEqual(int(row["oracle_wrong"]), int(pairs.min(axis=1).sum()))
                self.assertAlmostEqual(float(row["expected_gain_pp"]), 100 * (pairs.mean() - mistakes.mean()))

    def test_onset_by_adjacent_checkpoints(self):
        grid = rows("grid")
        for row in rows("estimates"):
            if row["method"] == "mlp":
                self.assertFalse(row["onset"])
                continue
            series = [r for r in grid if all(r[k] == row[k] for k in ("training_seed", "outcome", "method"))]
            self.assertTrue(series)
            first = next((a["step"] for a, b in zip(series, series[1:]) if
                          min(float(a["simultaneous_low"]), float(b["simultaneous_low"])) > 0.5), "")
            self.assertEqual(row["onset"], first)
