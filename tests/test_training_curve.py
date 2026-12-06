"""Check the archived curve against the preserved numerical log, without plotting."""

import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import unittest


class ArchivedTrainingCurveTests(unittest.TestCase):
    def test_curve_values_and_log_fingerprint_remain_aligned(self):
        folder = Path(__file__).resolve().parents[1] / "experiments/bert_headline_training"
        log = (folder / "training_log.txt").read_bytes()
        raw_points = re.findall(r"Epoch (\d+)/(\d+), Loss: ([0-9.eE+-]+)", log.decode())
        with (folder / "training_loss.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([(int(e), Decimal(loss)) for e, _, loss in raw_points],
                         [(int(row["epoch"]), Decimal(row["mean_minibatch_training_cross_entropy"]))
                          for row in rows])
        self.assertEqual([int(e) for e, _, _ in raw_points], list(range(1, 6)))
        self.assertTrue(all(int(total) == 5 for _, total, _ in raw_points))
        provenance = json.loads((folder / "provenance.json").read_text())
        self.assertEqual(hashlib.sha256(log).hexdigest(), provenance["log_sha256"])


if __name__ == "__main__":
    unittest.main()
