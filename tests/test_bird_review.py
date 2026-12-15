"""Exercise masked AI ordering and joint human pairing without real review exports."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from results.cifar10_pilot import bird_review as review


class BirdReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=review.PILOT)
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.ids = list("abcdef")
        self.packet = "test"
        self.key = {"packet_id": self.packet, "labels": ["bird", "horse", "unrecognizable"],
                    "rows": [{"arm": arm, "seed": seed, "id": name, "requested": "bird"}
                             for arm, names in [(review.BASELINE, "abc"), (review.CANDIDATE, "def")]
                             for seed, name in enumerate(names)]}
        review.write_json(self.out / "private_key.json", self.key)
        review.write_json(self.out / "run.json", {"paired_seeds": [0, 1, 2]})
        mocked = patch.object(review, "load_packet", return_value=(self.packet, self.ids, None))
        mocked.start()
        self.addCleanup(mocked.stop)

    def record(self, labels):
        with patch("sys.stdin", io.StringIO(json.dumps(labels))):
            review.record_ai(self.out)

    def test_mask_order_and_freeze(self):
        order = [{"id": name, "cohort": "paired"} for name in reversed(self.ids)]
        order.insert(1, {"id": "decoy", "cohort": "mask"})
        (self.out / "visual").mkdir()
        path = self.out / "visual/private_order.json"
        review.write_json(path, order)
        with self.assertRaises(ValueError):
            self.record(["bird"] * 6)
        labels = ["horse", "unrecognizable"] + ["bird"] * 5
        self.record(labels)
        frozen = review.read_json(self.out / "ai_review.json")
        self.assertEqual(frozen["ratings"], dict(zip(self.ids, ["bird"] * 5 + ["horse"])))
        self.assertEqual(frozen["sheet_ratings"], labels)
        with self.assertRaises(FileExistsError):
            self.record(["bird"] * 7)
        review.write_json(path, order[::-1])
        with self.assertRaisesRegex(ValueError, "changed"):
            review.compare(self.out, {"ai_mask": {}}, None)

    def test_joint_success_keeps_disagreement_in_denominator(self):
        self.record(["bird"] * 6)
        paths = []
        for role, visible in [("A", "abdef"), ("B", "bcd")]:
            paths.append(self.out / f"{role}.json")
            review.write_json(paths[-1], {"packet_id": self.packet, "reviewer": role, "ratings": {
                i: "bird" if i in visible else "unrecognizable" for i in self.ids
            }})
        airbench = (np.array(["bird"] * 6), np.zeros(6), {"checkpoint_sha256": "test"})
        with patch.object(review, "read_airbench_predictions", return_value=airbench):
            review.compare(self.out, {"airbench_sha256": "test"}, paths)
        changes = review.read_json(self.out / "review_comparison.json")["paired_changes"]
        self.assertEqual(changes["A"]["net"], 1)
        self.assertEqual(changes["B"]["net"], -1)
        self.assertEqual(changes["both_clear_bird"], {
            "gains": 1, "losses": 1, "net": 0, "both_success": 0,
            "both_failure": 1, "unchanged": 1, "rate_difference": 0.0,
        })
