"""Rebuild visual review counts and check the exact sheets and source strata."""
import csv
import unittest

from PIL import Image

from scripts.mnist_robustness import OUT as MATCHED
from scripts.mnist_visual_audit import OUT, PLAN, SPLIT_FILE, ballot, digest, read, sha, summarize


class VisualAuditTests(unittest.TestCase):
    def test_sheets(self):
        sheets = read(OUT / "sheets.json")
        self.assertEqual(sheets["protocol_sha256"], sha(PLAN))
        self.assertEqual(sheets["split_sha256"], sha(SPLIT_FILE))
        self.assertEqual(len(sheets["sheets"]), 6)
        for i, expected in enumerate(sheets["sheets"], 1):
            with Image.open(OUT / f"sheet_{i}.png") as image:
                self.assertEqual(digest(image.tobytes()), expected)

    def test_readings(self):
        with (OUT / "readings.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual("".join(r["read"] for r in rows), ballot())
        self.assertEqual(summarize(rows), read(OUT / "summary.json"))
        self.assertEqual(len({(r["model"], r["source"]) for r in rows}), 180)
        validation = set(read(SPLIT_FILE)["val"])
        with (MATCHED / "step201.csv").open(encoding="utf-8") as handle:
            scores = {(r["training_seed"], r["seed"]): r for r in csv.DictReader(handle)}
        for r in rows:
            if r["group"] == "real":
                self.assertIn(int(r["source"]), validation)
                continue
            ref = scores[r["model"], r["source"]]
            self.assertEqual((r["target"], r["lenet"], r["resnet"]),
                             (ref["digit"], ref["lenet_pred"], ref["resnet_pred"]))
            if ref["wrong"] == "1":
                group = "both_wrong" if ref["second_judge"] == "1" else "lenet_only_wrong"
            elif ref["second_judge"] == "1":
                group = "resnet_only_wrong"
            else:
                group = "both_correct_fragment" if ref["fragment"] == "1" else "both_correct_unflagged"
            self.assertEqual(r["group"], group)
