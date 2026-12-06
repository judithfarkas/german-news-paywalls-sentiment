"""Checks that paired tasks share one split and historical test files stay intact."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from news_thesis.splitting import prepare_splits


def write_sources(root):
    source = root / "sources"
    source.mkdir()
    n = 72
    joint = pd.DataFrame({"Headline": ["Headline " + str(i) for i in range(n)],
                          "Abstract": ["Abstract " + str(i) for i in range(n)],
                          "Headline Score": np.resize([-1, 0, 1], n),
                          "Abstract Score": np.resize([1, -1, 0], n),
                          "Link": ["https://example.invalid/" + str(i) for i in range(n)]})
    joint.to_csv(root / "final_sentiment_testset.csv", index=False)
    for stem, text in [("headlines", "Headline"), ("abstracts", "Abstract")]:
        for split, rows in [("train", joint.iloc[:60]), ("test", joint.iloc[60:])]:
            rows[[text, text + " Score"]].to_csv(source / (stem + "_" + split + ".csv"), index=False)
    order = np.random.RandomState(42).permutation(60)
    reference = root / "saved_validation.csv"
    joint.iloc[order[:12]][["Headline", "Headline Score"]].to_csv(reference, index=False)
    return source, reference


class SplitPreparationTests(unittest.TestCase):
    def test_paired_split_and_byte_identical_heldout_data(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, reference = write_sources(root)
            old = {p.name: p.read_bytes() for p in source.iterdir()}
            output = root / "prepared"
            result = prepare_splits(source, output, reference)
            self.assertTrue(result["validation_reference_verified"])
            self.assertFalse(result["stratified"])
            for split, size in [("train", 48), ("val", 12), ("test", 12)]:
                headlines = pd.read_csv(output / ("headlines_" + split + ".csv"))
                abstracts = pd.read_csv(output / ("abstracts_" + split + ".csv"))
                self.assertEqual(len(headlines), size)
                self.assertEqual(headlines.Headline.str.split().str[-1].tolist(),
                                 abstracts.Abstract.str.split().str[-1].tolist())
                self.assertEqual(result["outputs"]["headlines_" + split + ".csv"]["n"], size)
            for stem in ["headlines", "abstracts"]:
                name = stem + "_test.csv"
                self.assertEqual((output / name).read_bytes(), old[name])
                self.assertEqual(result["sources"][name]["sha256"], result["outputs"][name]["sha256"])
                self.assertEqual(set(result["exact_stripped_text_overlap"][stem].values()), {0})
            self.assertEqual({p.name: p.read_bytes() for p in source.iterdir()}, old)
            self.assertNotIn(directory, (output / "split_manifest.json").read_text())

    def test_refuses_to_overwrite_source_or_existing_outputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, reference = write_sources(root)
            with self.assertRaises(FileExistsError):
                prepare_splits(source, source, reference)
            output = root / "prepared"
            prepare_splits(source, output, reference)
            with self.assertRaises(FileExistsError):
                prepare_splits(source, output, reference)

    def test_rejects_misaligned_tasks_and_mismatched_saved_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, reference = write_sources(root)
            abstracts = pd.read_csv(source / "abstracts_train.csv")
            abstracts.iloc[::-1].to_csv(source / "abstracts_train.csv", index=False)
            with self.assertRaisesRegex(ValueError, "not paired"):
                prepare_splits(source, root / "prepared", reference)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, reference = write_sources(root)
            frame = pd.read_csv(reference)
            frame.iloc[::-1].to_csv(reference, index=False)
            with self.assertRaisesRegex(ValueError, "validation reference"):
                prepare_splits(source, root / "prepared", reference)

    def test_rejects_test_overlap_and_missing_pairing_reference(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, reference = write_sources(root)
            for stem in ["headlines", "abstracts"]:
                frame = pd.read_csv(source / (stem + "_train.csv"))
                frame.iloc[:12].to_csv(source / (stem + "_test.csv"), index=False)
            with self.assertRaisesRegex(ValueError, "both the original train and test"):
                prepare_splits(source, root / "prepared", reference)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, reference = write_sources(root)
            (root / "final_sentiment_testset.csv").unlink()
            with self.assertRaises(FileNotFoundError):
                prepare_splits(source, root / "prepared", reference)


if __name__ == "__main__":
    unittest.main()
