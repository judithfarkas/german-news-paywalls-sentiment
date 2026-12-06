"""Independent count, missingness, and model-specification checks."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from news_thesis.analysis import build_tables, publication_counts
from news_thesis.dataset import validate_articles
from news_thesis.regression import fit_model, coefficient_table


def articles(n=320):
    rng = np.random.default_rng(42)
    outlet = np.resize(["Bild", "SZ", "Spiegel", "Welt"], n)
    plus = rng.integers(0, 2, n)
    return pd.DataFrame({
        "News Website": outlet, "Plus": plus,
        "DateTime": pd.to_datetime("2019-01-01") + pd.to_timedelta(rng.integers(0, 1461, n), unit="D"),
        "Body Words": np.round(300 + 100 * plus + rng.normal(0, 30, n)),
        "News Agency": np.where(outlet == "Bild", np.nan, rng.integers(0, 2, n)),
        "Section": rng.choice(["Politik", "Wirtschaft", "News"], n),
        "Headline Sentiment": rng.choice([-1, 0, 1], n, p=[.3, .6, .1]),
        "Abstract Sentiment": rng.choice([-1, 0, 1], n, p=[.3, .6, .1]),
        "Link": ["https://example.invalid/" + str(i) for i in range(n)],
    })


class AnalysisTests(unittest.TestCase):
    def test_all_groupings_preserve_article_counts(self):
        tables = build_tables(articles())
        for name, table in tables.items():
            if name != "nonagency_summary":
                with self.subTest(table=name):
                    self.assertEqual(int(table.n.sum()), 320)
        for name in ["outlet_summary", "pooled_summary", "nonagency_summary"]:
            for task in ["headline", "abstract"]:
                columns = [task + "_" + value for value in ["negative", "neutral", "positive"]]
                np.testing.assert_array_equal(tables[name][columns].sum(axis=1), tables[name].n)

    def test_unknown_agency_is_excluded_only_from_sensitivity_subset(self):
        frame = articles()
        tables = build_tables(frame)
        self.assertNotIn("Bild", set(tables["nonagency_summary"].outlet))
        self.assertEqual(tables["nonagency_summary"].n.sum(), frame["News Agency"].eq(0).sum())
        self.assertEqual(tables["outlet_summary"].n.sum(), len(frame))

    def test_weekday_and_time_window_boundaries(self):
        frame = articles(4)
        frame["DateTime"] = pd.to_datetime(["2022-12-26 00:00", "2022-12-26 03:59",
                                                "2022-12-25 04:00", "2022-12-25 23:59"])
        self.assertEqual(set(publication_counts(frame, "weekday").weekday), {0, 6})
        self.assertEqual(set(publication_counts(frame, "day_period").day_period), {0, 4, 20})
        with self.assertRaises(ValueError):
            publication_counts(frame, "invalid")

    def test_schema_rejects_invalid_counts_flags_links_and_dates(self):
        validate_articles(articles())
        for column, value in [("Plus", 2), ("News Agency", 2), ("Headline Sentiment", 2),
                              ("Body Words", np.inf), ("Body Words", -.5), ("DateTime", None),
                              ("DateTime", "2023-01-01"), ("DateTime", "2018-12-31")]:
            with self.subTest(column=column):
                frame = articles()
                frame.loc[0, column] = value
                with self.assertRaises(ValueError):
                    validate_articles(frame)
        frame = articles()
        frame.loc[1, "Link"] = frame.loc[0, "Link"]
        with self.assertRaises(ValueError):
            validate_articles(frame)


class RegressionTests(unittest.TestCase):
    def test_length_model_recovers_synthetic_effect_and_records_sample(self):
        result = fit_model(articles(), family="length", controls=True)
        self.assertAlmostEqual(result.params["Plus"], 100, delta=12)
        self.assertEqual(result.study_metadata["included_n"], 320)
        self.assertEqual(result.study_metadata["reference_categories"]["section"], "Economy")
        self.assertEqual(set(coefficient_table(result).columns),
                         {"term", "coefficient", "std_error", "p_value", "ci_low", "ci_high", "n"})

    def test_agency_model_records_exclusions_and_keeps_backup_frame(self):
        frame = articles()
        original = frame.copy(deep=True)
        result = fit_model(frame, include_agency=True, controls=True)
        self.assertEqual(result.study_metadata["excluded_n"], 80)
        self.assertEqual(result.study_metadata["included_n"], 240)
        pd.testing.assert_frame_equal(frame, original)
        with self.assertRaises(ValueError):
            fit_model(frame, include_agency=True, outlet="Bild")

    def test_multinomial_table_preserves_polarity_reference(self):
        result = fit_model(articles(), family="sentiment", controls=True)
        table = coefficient_table(result)
        self.assertEqual(set(table.outcome), {"0", "1"})
        self.assertEqual(set(table.reference), {"-1"})
        self.assertTrue(np.isfinite(table.coefficient).all())

    def test_no_variation_and_unknown_controls_fail_explicitly(self):
        frame = articles()
        frame["Plus"] = 0
        with self.assertRaises(ValueError):
            fit_model(frame)
        frame = articles()
        frame.loc[0, "Section"] = "Unmapped section"
        with self.assertRaises(ValueError):
            fit_model(frame, controls=True)


if __name__ == "__main__":
    unittest.main()
