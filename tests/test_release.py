"""The public release must stay text-free, complete, and reproducible."""

import gzip
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from news_thesis.analysis import build_tables
from news_thesis.dataset import read_articles
from news_thesis.release import (CORPUS_COLUMNS, GOLD_COLUMNS, SAMPLE_COLUMNS, corpus_release,
                                 export_release, split_assignments)

SECRET = "PRIVATE-ARTICLE-TEXT"


def sample(n=40):
    rng = np.random.default_rng(7)
    outlet = np.resize(["Bild", "SZ", "Spiegel", "Welt"], n)
    return pd.DataFrame({
        "News Website": outlet,
        "DateTime": (pd.Timestamp("2019-01-01") + pd.to_timedelta(rng.integers(0, 1461 * 24, n), unit="h")).astype(str),
        "Section": rng.choice(["Politik", "News"], n), "Plus": rng.integers(0, 2, n),
        "News Agency": np.where(outlet == "Bild", np.nan, rng.integers(0, 2, n)),
        "Body Words": rng.integers(50, 900, n).astype(float),
        "Headline": [SECRET + " headline " + str(i) for i in range(n)],
        "Abstract": [SECRET + " abstract " + str(i) for i in range(n)],
        "Theme Tags": str([SECRET]), "Source": SECRET + "/dpa",
        "Link": ["https://example.invalid/" + o.lower() + "/" + str(i) for i, o in enumerate(outlet)],
        "Headline Sentiment": rng.choice([-1, 0, 1], n), "Abstract Sentiment": rng.choice([-1, 0, 1], n),
    })


def gold(n=10):
    return pd.DataFrame({
        "News Website": np.resize(["Bild", "SZ"], n),
        "Headline": [SECRET + " gold " + str(i) for i in range(n)],
        "Abstract": [SECRET + " gold abstract " + str(i) for i in range(n)],
        "Headline Score": np.resize([-1.0, 0.0, 1.0], n), "Abstract Score": np.resize([0.0, 1.0, -1.0], n),
        "Link": ["https://example.invalid/gold/" + str(i) for i in range(n)],
    })


def write_splits(directory, gold_frame, parts=((0, 6), (6, 8), (8, 10))):
    directory.mkdir(parents=True, exist_ok=True)
    for split, (start, stop) in zip(["train", "val", "test"], parts):
        gold_frame.iloc[start:stop][["Headline", "Headline Score"]].to_csv(
            directory / ("headlines_" + split + ".csv"), index=False)


def write_inputs(root):
    """Private inputs: a sample, a gold standard, splits, two cleaned outlets and one raw outlet."""
    root.mkdir(parents=True, exist_ok=True)
    frame, gold_frame = sample(), gold()
    frame.to_csv(root / "sample.csv", index=False)
    gold_frame.to_csv(root / "gold.csv", index=False)
    write_splits(root / "splits", gold_frame)
    cleaned = []
    for outlet in ["Bild", "Spiegel", "Welt"]:
        rows = frame.loc[frame["News Website"].eq(outlet)].drop(columns=["Headline Sentiment", "Abstract Sentiment"])
        rows = pd.concat([rows, rows.head(1).assign(Link="https://example.invalid/extra/" + outlet)])
        cleaned.append(root / (outlet + "_main_df.csv"))
        rows.to_csv(cleaned[-1], index=False)
    sz = frame.loc[frame["News Website"].eq("SZ")]
    dates = pd.to_datetime(sz["DateTime"])
    raw = pd.DataFrame({"News Website": "SZ", "Headline": sz["Headline"], "Date": dates.dt.strftime("%d.%m.%Y"),
                        "Time": dates.dt.strftime("%H:%M"), "Section": sz["Section"], "Source": sz["Source"],
                        "Plus": sz["Plus"], "Abstract": sz["Abstract"], "Body Words": sz["Body Words"],
                        "Link": sz["Link"]})
    raw = pd.concat([raw, raw.head(1), raw.head(1).assign(Date=np.nan, Time=np.nan, Link="https://example.invalid/undated")])
    raw.to_csv(root / "sz_raw.csv", index=False)
    return root / "sample.csv", root / "gold.csv", root / "splits", cleaned, [root / "sz_raw.csv"]


def read_output(path):
    data = path.read_bytes()
    return gzip.decompress(data) if path.suffix == ".gz" else data


class ReleaseTests(unittest.TestCase):
    def test_release_is_text_free_and_whitelisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "release"
            export_release(*write_inputs(Path(tmp) / "private"), out)
            for name, columns in [("corpus_links.csv.gz", CORPUS_COLUMNS), ("sample_labels.csv.gz", SAMPLE_COLUMNS),
                                  ("gold_labels.csv", GOLD_COLUMNS)]:
                with self.subTest(file=name):
                    data = read_output(out / name)
                    self.assertNotIn(SECRET.encode(), data)
                    self.assertEqual(data.decode().splitlines()[0], ",".join(columns))
            self.assertNotIn(SECRET, (out / "manifest.json").read_text())

    def test_sample_release_reproduces_aggregate_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            inputs = write_inputs(Path(tmp) / "private")
            export_release(*inputs, Path(tmp) / "release")
            original = build_tables(read_articles(inputs[0]))
            released = build_tables(read_articles(Path(tmp) / "release" / "sample_labels.csv.gz"))
            for name in original:
                with self.subTest(table=name):
                    pd.testing.assert_frame_equal(original[name], released[name])

    def test_release_bytes_are_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            inputs = write_inputs(Path(tmp) / "private")
            first, second = export_release(*inputs, Path(tmp) / "a"), export_release(*inputs, Path(tmp) / "b")
            self.assertEqual(first["outputs"], second["outputs"])

    def test_corpus_marks_stage_deduplicates_raw_and_flags_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, cleaned, raw = write_inputs(Path(tmp) / "private")
            frame = sample()
            corpus, dropped = corpus_release(cleaned, raw, frame["Link"])
            self.assertEqual(dropped, 1)
            self.assertTrue(corpus["Link"].is_unique)
            self.assertEqual(set(corpus.loc[corpus["News Website"].eq("SZ"), "Stage"]), {"raw"})
            self.assertEqual(set(corpus.loc[corpus["News Website"].ne("SZ"), "Stage"]), {"cleaned"})
            self.assertEqual(int(corpus["In Sample"].sum()), len(frame))
            self.assertEqual(int(corpus["In Sample"].eq(0).sum()), 4)
            undated = corpus.loc[corpus["Link"].eq("https://example.invalid/undated")]
            self.assertTrue(undated["DateTime"].isna().all())

    def test_corpus_rejects_inconsistent_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, cleaned, raw = write_inputs(Path(tmp) / "private")
            links = sample()["Link"]
            with self.assertRaises(ValueError):
                corpus_release(cleaned, raw, list(links) + ["https://example.invalid/missing"])
            with self.assertRaisesRegex(ValueError, "both cleaned and raw"):
                corpus_release(cleaned, raw + cleaned[:1], links)
            undated = Path(tmp) / "undated.csv"
            pd.read_csv(cleaned[0]).assign(DateTime=np.nan).to_csv(undated, index=False)
            with self.assertRaises(ValueError):
                corpus_release([undated], [], [])

    def test_every_gold_article_gets_exactly_one_split(self):
        frame = gold()
        with tempfile.TemporaryDirectory() as tmp:
            write_splits(Path(tmp) / "ok", frame)
            assigned = split_assignments(Path(tmp) / "ok", frame)
            self.assertEqual(sorted(pd.Series(assigned).value_counts().to_dict().items()),
                             [("test", 2), ("train", 6), ("validation", 2)])
            for name, parts in [("overlap", ((0, 6), (5, 8), (8, 10))), ("missing", ((0, 6), (6, 8), (8, 9)))]:
                with self.subTest(case=name), self.assertRaises(ValueError):
                    write_splits(Path(tmp) / name, frame, parts)
                    split_assignments(Path(tmp) / name, frame)
            with self.assertRaises(ValueError):
                split_assignments(Path(tmp) / "ok", frame.iloc[:-1])

    def test_refuses_to_write_next_to_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            inputs = write_inputs(Path(tmp) / "private")
            with self.assertRaises(ValueError):
                export_release(*inputs, Path(tmp) / "private")


if __name__ == "__main__":
    unittest.main()
