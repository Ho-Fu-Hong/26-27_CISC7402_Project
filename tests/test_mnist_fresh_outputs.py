"""Check the published MNIST tables without the local trajectories, source snapshot or GPU."""
import csv
import unittest

import numpy as np

from scripts.mnist_fresh import GRID, OUT, P, PLAN, TEST, read, sha


def table(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class FreshOutputTests(unittest.TestCase):
    def test_gate_precedes_every_cohort(self):
        gate = read(OUT / "validation_gate.json")
        self.assertEqual(gate["protocol_sha256"], sha(PLAN))
        self.assertEqual(gate["validation_sha256"], read(OUT / "validation_run.json")["archive_sha256"])
        self.assertGreater(gate["validation_positive_rms"]["pointwise_95"][0], 0.5)
        self.assertEqual(gate["validation_positive_rms"]["eligible_digits"], 10)
        for name in TEST:
            run = read(OUT / f"{name}_run.json")
            self.assertLess(gate["frozen_at"], run["started"])
            self.assertEqual(run["gate_sha256"], sha(OUT / "validation_gate.json"))
            self.assertEqual(run["protocol_sha256"], sha(PLAN))
            self.assertEqual(run["sampler_sha256"], read(OUT / "smoke_run.json")["sampler_sha256"])

    def test_step_201_by_direct_comparison(self):
        labels = table("labels")
        rms = {row["seed"]: row for row in table("strength")}
        self.assertEqual(len(labels), len(rms))
        for name in TEST:
            rows = [r for r in labels if r["cohort"] == name]
            start, size = P["cohorts"][name]
            self.assertEqual([int(r["seed"]) for r in rows], list(range(start, start + size)))
            for r in rows:
                self.assertEqual((r["digit"], name), (rms[r["seed"]]["digit"], rms[r["seed"]]["cohort"]))
                self.assertEqual(int(r["wrong"]), int(r["pred"] != r["digit"]))
            digit_aucs = []
            for digit in range(10):
                group = [r for r in rows if int(r["digit"]) == digit]
                self.assertEqual(len(group), 100)
                wrong = np.array([r["wrong"] == "1" for r in group])
                if not wrong.any() or wrong.all():
                    continue
                scores = np.array([[float(r["hal_201"]), float(rms[r["seed"]]["rms_201"])] for r in group])
                delta = scores[wrong, None] - scores[None, ~wrong]
                digit_aucs.append(((delta > 0) + 0.5 * (delta == 0)).mean(axis=(0, 1)))
            hal, rms_auc = np.mean(digit_aucs, axis=0)
            self.assertAlmostEqual(hal, read(OUT / "hal.json")[name]["auc_201"])
            conditions = read(OUT / "condition.json")[name]
            self.assertAlmostEqual(rms_auc, conditions["strong_condition"]["auc_201"])
            self.assertAlmostEqual(1 - rms_auc, conditions["weak_condition"]["auc_201"])

    def test_first_adjacent_lower_bounds(self):
        for name in TEST:
            for method in ("hal", "weak_condition", "strong_condition"):
                prefix = "hal" if method == "hal" else "condition"
                rows = table(prefix + "_grid")
                good = {int(r["reverse_step"]) for r in rows if r["method"] == method
                        and r["cohort"] == name and float(r["simultaneous_low"]) > 0.5}
                expected = next((s for s, t in zip(GRID, GRID[1:]) if s in good and t in good), None)
                cohort = read(OUT / f"{prefix}.json")[name]
                self.assertEqual(expected, (cohort if method == "hal" else cohort[method])["onset"])

    def test_every_retention_decision(self):
        labels = {int(row["seed"]): row for row in table("labels")}
        pairs = table("selection_pairs")
        seen, gains = set(), []
        for index, name in enumerate(TEST):
            rows = [r for r in pairs if r["cohort"] == name]
            self.assertEqual(len(rows), 500)
            uniform = np.random.default_rng([P["random_seed"], index]).integers(2, size=len(rows))
            ties = np.random.default_rng([P["tie_seed"], index]).integers(2, size=len(rows))
            for i, row in enumerate(rows):
                first = P["cohorts"][name][0] + i // 50 + 20 * (i % 50)
                pool = [first, first + 10]
                self.assertEqual(pool, [int(row["seed_a"]), int(row["seed_b"])])
                seen.update(pool)
                scores = [float(labels[k]["hal_201"]) for k in pool]
                winner = pool[ties[i] if scores[0] == scores[1] else int(np.argmin(scores))]
                random = pool[uniform[i]]
                self.assertEqual((winner, random), (int(row["hal_seed"]), int(row["random_seed"])))
                gains.append(int(labels[random]["wrong"]) - int(labels[winner]["wrong"]))
                self.assertEqual(gains[-1], int(row["gain"]))
        self.assertEqual(seen, set(labels))
        combined = read(OUT / "selection.json")["combined"]
        self.assertEqual((gains.count(1), gains.count(-1), sum(gains)),
                         (combined["gains"], combined["losses"], combined["net"]))
