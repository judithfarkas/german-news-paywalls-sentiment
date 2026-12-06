"""The public data reproduces the numbers printed in the thesis."""

import importlib.util
from pathlib import Path
import unittest

import pandas as pd

from news_thesis.evaluation import evaluate_counts

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("plot_findings", ROOT / "scripts/plot_findings.py")
FINDINGS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FINDINGS)

# Table 1 (free, Plus). The cleaned SZ list was not preserved; data/README.md documents
# the extra rows in the preserved Bild and Welt datasets.
TABLE_1 = {"Spiegel": (57086, 10131), "Bild": (103369, 15421), "Welt": (48346, 16104)}
EXTRA_ROWS = {"Spiegel": (0, 0), "Bild": (2, 2), "Welt": (0, 5)}
# Section 6.2: mean monthly Plus share in 2019, and the share in the first and last month.
PLUS_2019 = {"Spiegel": 11.86, "Bild": 12.22, "Welt": 15.33}
PLUS_FIRST_LAST = {"Spiegel": (8.81, 25.54), "Welt": (11.72, 28.48)}
# Table 4 (free, Plus).
TABLE_4 = {"Spiegel": (19037, 3301), "Bild": (34055, 5117), "Welt": (16185, 5312),
           "SZ": (16284, 2870)}
# Table 5: % negative, % neutral, % positive and mean label; free row, then Plus row.
TABLE_5 = {
    "Headline": {
        "Spiegel": ((12.81, 86.38, .81, -.1200), (38.66, 59.95, 1.39, -.3726)),
        "Bild": ((27.95, 69.78, 2.27, -.2568), (41.65, 56.81, 1.54, -.4010)),
        "Welt": ((21.14, 78.07, .78, -.2036), (43.84, 54.61, 1.54, -.4230)),
        "SZ": ((18.41, 80.05, 1.54, -.1688), (29.86, 68.12, 2.02, -.2784)),
    },
    "Abstract": {
        "Spiegel": ((17.31, 80.72, 1.98, -.1533), (39.93, 58.07, 2.00, -.3793)),
        "Bild": ((39.69, 51.37, 8.94, -.3076), (52.00, 38.87, 9.13, -.4288)),
        "Welt": ((22.01, 75.92, 2.07, -.1994), (45.18, 51.86, 2.96, -.4223)),
        "SZ": ((24.87, 72.33, 2.79, -.2208), (40.73, 55.92, 3.34, -.3739)),
    },
}
# Table 3: accuracy, macro-F1, macro precision, macro recall. SentiWS has no archived
# predictions. The precision and recall printed for fine-tuned GPT do not follow from
# its archived predictions (data/README.md); its accuracy and F1 do.
TABLE_3 = {
    ("Headline", "GerVADER (lexicon)"): (.44, .37, .39, .52),
    ("Abstract", "GerVADER (lexicon)"): (.28, .27, .38, .47),
    ("Headline", "German BERT"): (.77, .58, .84, .54),
    ("Abstract", "German BERT"): (.72, .64, .64, .64),
    ("Headline", "GPT-3.5 (fine-tuned)"): (.83, .73, .63, .65),
    ("Abstract", "GPT-3.5 (fine-tuned)"): (.84, .79, .68, .73),
}
PRECISION_RECALL_DIFFER = {("Headline", "GPT-3.5 (fine-tuned)"),
                           ("Abstract", "GPT-3.5 (fine-tuned)")}


class ThesisNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = pd.read_csv(ROOT / "data/release/corpus_links.csv.gz")
        cls.sample = pd.read_csv(ROOT / "data/release/sample_labels.csv.gz")

    def test_table_1_cleaned_datasets(self):
        cleaned = self.corpus[self.corpus["Stage"] == "cleaned"]
        counts = cleaned.groupby(["News Website", "Plus"]).size()
        self.assertEqual(set(cleaned["News Website"]), set(TABLE_1))
        for outlet, (free, plus) in TABLE_1.items():
            extra_free, extra_plus = EXTRA_ROWS[outlet]
            self.assertEqual((counts[(outlet, 0)], counts[(outlet, 1)]),
                             (free + extra_free, plus + extra_plus), outlet)

    def test_plus_share_over_time(self):
        share = FINDINGS.plus_share(self.corpus)
        self.assertEqual((str(share.index[0]), str(share.index[-1])), ("2019-01", "2022-12"))
        for outlet, printed in PLUS_2019.items():
            self.assertAlmostEqual(share.loc["2019", outlet].mean(), printed, places=2)
        for outlet, (first, last) in PLUS_FIRST_LAST.items():
            self.assertAlmostEqual(share[outlet].iloc[0], first, places=2)
            self.assertAlmostEqual(share[outlet].iloc[-1], last, places=2)

    def test_table_4_sentiment_sample(self):
        counts = self.sample.groupby(["News Website", "Plus"]).size()
        self.assertEqual(len(self.sample), 102161)
        for outlet, (free, plus) in TABLE_4.items():
            self.assertEqual((counts[(outlet, 0)], counts[(outlet, 1)]), (free, plus), outlet)

    def test_table_5_sentiment_shares(self):
        for task, outlets in TABLE_5.items():
            for outlet, rows in outlets.items():
                for plus, printed in enumerate(rows):
                    selected = (self.sample["News Website"] == outlet) & (self.sample["Plus"] == plus)
                    labels = self.sample.loc[selected, task + " Sentiment"]
                    shares = [labels.eq(label).mean() * 100 for label in (-1, 0, 1)]
                    for share, value in zip(shares, printed[:3]):
                        # 38.655 (Spiegel Plus headlines, negative) is printed as 38.66.
                        self.assertAlmostEqual(share, value, delta=.0051)
                    self.assertAlmostEqual(labels.mean(), printed[3], delta=.00005)

    def test_table_3_classifier_scores(self):
        runs = {(run["task"], run["model"]): run
                for run in evaluate_counts(ROOT / "data/aggregated/model_validation.json")}
        for key, (accuracy, f1, precision, recall) in TABLE_3.items():
            self.assertAlmostEqual(runs[key]["accuracy"], accuracy, places=2)
            self.assertAlmostEqual(runs[key]["macro_f1"], f1, places=2)
            if key not in PRECISION_RECALL_DIFFER:
                self.assertAlmostEqual(runs[key]["macro_precision"], precision, places=2)
                self.assertAlmostEqual(runs[key]["macro_recall"], recall, places=2)


if __name__ == "__main__":
    unittest.main()
