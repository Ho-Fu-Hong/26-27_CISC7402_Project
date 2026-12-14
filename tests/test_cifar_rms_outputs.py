"""Audit the committed study without a GPU, personal ratings or the local RGB checkpoints."""
import random
import unittest

import numpy as np

from scripts.cifar_rms_analysis import (CLASSES, KS, OUT, P, check_decisions, comparison, correct,
                                         effects, join_visual, main_test, read, scores, validate_lock)
from scripts.cifar_rms_classes import class_results, confidence
from scripts.cifar_rms_review import ballot, csv_rows, verified


class RgbOutputs(unittest.TestCase):
    def test_readings_match_shuffled_ids(self):
        control_sets = []
        for phase in ("validation", "confirmation"):
            packet = read(OUT / f"{phase}_ai_packet.json")
            labels = ballot(phase)
            rows = verified(phase)
            self.assertEqual(len(rows), packet["sample_count"])
            rng = random.Random(packet["order_seed"])
            ids = rng.sample(range(1000000, 10000000), len(rows))
            self.assertEqual(ids, [int(r["image_id"]) for r in rows])
            order = list(range(len(rows)))
            rng.shuffle(order)
            self.assertEqual(labels, [rows[i]["visual"] for i in order])
            controls = [r for r in rows if r["arm"] == "real"]
            self.assertEqual([r["target"] for r in controls], [v for v in CLASSES for _ in range(2)])
            control_sets.append({int(r["seed"]) for r in controls})
        self.assertFalse(set.intersection(*control_sets))

    def test_frozen_stages(self):
        self.assertEqual(validate_lock(), read(OUT / "selected.json")["secondary"])
        self.assertTrue(read(OUT / "smoke_both.json")["exact_replay"])
        prefix = read(OUT / "confirmation_freeze.json")
        suffix = read(OUT / "confirmation_suffix.json")
        self.assertLess(prefix["frozen"], suffix["suffix_start"])
        self.assertEqual(prefix["weights"], suffix["weights"])
        self.assertEqual(prefix["weights"]["trained"], read(OUT / "train_full.json")["checkpoint_sha256"])
        self.assertEqual(prefix["scores_sha256"], suffix["scores_sha256"])
        self.assertEqual(len(check_decisions()), sum(P["confirmation"][1] // k for k in KS))

    def test_transfer_and_k(self):
        self.assertEqual(main_test(), read(OUT / "transfer.json"))
        decisions = check_decisions()
        outcomes = correct(join_visual("confirmation", scores("confirmation"), "trained"))
        rebuilt = effects(outcomes, decisions)
        self.assertEqual(rebuilt, read(OUT / "pools.json")["results"])
        for row in rebuilt:
            self.assertEqual(row["net"], row["retained"] - row["first"])
            self.assertEqual(row["net"], row["gains"] - row["losses"])
            self.assertLessEqual(row["retained"], row["oracle"])
            self.assertAlmostEqual(row["uniform"] / row["n"], outcomes.mean())
            self.assertAlmostEqual(row["vs_uniform"]["gain_pp"],
                                   100 * (row["retained"] / row["n"] - outcomes.mean()))
        # Independently enumerate same-class pairs with the raw RMS values.
        risk = np.array([float(r["rms279"]) for r in scores("confirmation")])
        hits = 0
        for digit in range(10):
            for first in range(digit, len(outcomes), 20):
                j = first if risk[first] <= risk[first + 10] else first + 10
                hits += outcomes[j]
        self.assertEqual(hits, rebuilt[0]["retained"])

    def test_classifier_comparison(self):
        stored = read(OUT / "disagreement.json")
        original = stored.pop("historical")
        self.assertEqual(original["counts"][-1]["n"], 90)
        self.assertEqual(stored, comparison())
        for row in stored["confirmation"]["trained"]:
            self.assertEqual(row["visual"] + row["unclear"] + row["visual_wrong"], row["n"])
            self.assertEqual(row["visual_only"] + row["both"], row["visual"])
            self.assertEqual(row["airbench_only"] + row["both"], row["airbench"])
            self.assertEqual(row["n"], row["both"] + row["airbench_only"] + row["visual_only"] + row["neither"])

    def test_per_class_tables(self):
        for name, rebuilt in [("per_class", class_results()), ("confidence", confidence())]:
            published = csv_rows(OUT / (name + ".csv"))
            self.assertEqual(len(published), len(rebuilt))
            for actual, row in zip(rebuilt, published):
                for key, value in actual.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(float(row[key]), value)
                    else:
                        self.assertEqual(row[key], "" if value is None else str(value))
        rows = csv_rows(OUT / "per_class.csv")
        for r in read(OUT / "pools.json")["results"]:
            group = [g for g in rows if int(g["k"]) == r["k"] and g["policy"] == r["policy"]]
            for field in ("n", "retained", "uniform", "first", "gains", "losses", "net"):
                self.assertEqual(sum(float(g[field]) for g in group), r[field])
