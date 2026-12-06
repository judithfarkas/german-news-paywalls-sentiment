"""Offline fixtures for publisher extraction and cleaning decisions."""

from datetime import date
import unittest

import pandas as pd

from news_thesis.cleaning import clean_articles, infer_agency
from news_thesis.collection import archive_url, parse_archive, parse_article


def fixture(**updates):
    row = {"News Website": "Spiegel", "Link": "https://example.invalid/a", "Headline": "Headline",
           "Abstract": "Abstract", "News Plus": 0, "Date": "01.01.2020", "Time": "12:00",
           "Body Words": 12, "Body Characters": 80, "Source": "Reuters", "Section": "Politik"}
    row.update(updates)
    return row


class CleaningTests(unittest.TestCase):
    def test_maps_flags_dates_and_preserves_input(self):
        raw = pd.DataFrame([fixture()])
        original = raw.copy(deep=True)
        result = clean_articles(raw)
        self.assertEqual(int(result.loc[0, "Plus"]), 0)
        self.assertEqual(result.loc[0, "DateTime"], pd.Timestamp("2020-01-01 12:00"))
        self.assertEqual(int(result.loc[0, "News Agency"]), 1)
        self.assertNotIn("News Plus", result)
        pd.testing.assert_frame_equal(raw, original)

    def test_conflicting_duplicate_access_flags_require_resolution(self):
        raw = pd.DataFrame([fixture(), fixture(**{"News Plus": 1})])
        with self.assertRaisesRegex(ValueError, "contradictory Plus"):
            clean_articles(raw)

    def test_historical_repeated_preview_exclusion(self):
        rows = [fixture(Link="https://example.invalid/" + str(i), Abstract="Abstract " + str(i)) for i in range(3)]
        result = clean_articles(pd.DataFrame(rows))
        self.assertTrue(result.empty)

    def test_welt_prefers_duplicate_with_measured_body(self):
        rows = [fixture(**{"News Website": "Welt", "Body Words": None}),
                fixture(**{"News Website": "Welt", "Body Words": 20})]
        result = clean_articles(pd.DataFrame(rows))
        self.assertEqual(len(result), 1)
        self.assertEqual(int(result.loc[0, "Body Words"]), 20)

    def test_bild_missing_agency_is_not_invented(self):
        self.assertTrue(pd.isna(infer_agency("Some author", "Bild")))
        self.assertTrue(pd.isna(infer_agency(None, "SZ")))
        self.assertEqual(infer_agency("Author in Napoli", "Welt"), 0)
        self.assertEqual(infer_agency("Author / AP", "Welt"), 1)

    def test_rejects_invalid_counts(self):
        for value in [-1, 2.5, float("inf")]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                clean_articles(pd.DataFrame([fixture(**{"Body Words": value})]))

    def test_retains_sz_missing_abstract_for_later_sample_selection(self):
        result = clean_articles(pd.DataFrame([fixture(**{"News Website": "SZ", "Abstract": None})]))
        self.assertEqual(len(result), 1)
        self.assertTrue(pd.isna(result.loc[0, "Abstract"]))


class CollectionTests(unittest.TestCase):
    def test_historical_url_shapes(self):
        day = date(2020, 2, 3)
        self.assertTrue(archive_url("Spiegel", day).endswith("artikel-03.02.2020.html"))
        self.assertTrue(archive_url("Welt", day).endswith("nachrichten-vom-3-2-2020.html"))
        self.assertTrue(archive_url("SZ", day, "politik", 2).endswith("/archiv/politik/2020/02/page/2"))

    def test_bild_headline_survives_missing_kicker_and_video_is_excluded(self):
        html = '''<article class="stage-feed-item"><span class="stage-feed-item__channel">Politik</span>
        <span class="stage-feed-item__headline">A headline</span><a class="stage-feed-item__link" href="/story.html"></a>
        <div class="stage-feed-item__marks"><time>09:45 Uhr</time></div></article>
        <article class="stage-feed-item"><span class="stage-feed-item__channel">Politik</span><svg class="stage-feed-item__video"></svg></article>'''
        rows = parse_archive(html, "Bild", date(2020, 2, 3))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Headline"], "A headline")
        self.assertEqual(rows[0]["Time"], "09:45")
        self.assertEqual(rows[0]["Link"], "https://www.bild.de/story.html")

    def test_sz_does_not_invent_publication_day_from_monthly_archive(self):
        html = '''<div class="entrylist__entry"><a class="entrylist__link" href="/politik/story"></a>
        <em class="entrylist__title">Headline</em><img class="entrylist__payicon"></div>'''
        row = parse_archive(html, "SZ", date(2020, 2, 1), "politik")[0]
        self.assertIsNone(row["Date"])
        self.assertEqual(row["Archive Plus"], 1)
        self.assertEqual(row["Section"], "Politik")

    def test_spiegel_and_welt_archive_metadata(self):
        html = '''<article aria-label="story"><a title="Headline 12.34" href="/politik/a"></a>
        <span>Politik</span><span>3. Februar, 09.15 Uhr</span><svg id="spon-spplus-flag-m"></svg></article>'''
        spiegel = parse_archive(html, "Spiegel", date(2020, 2, 3))[0]
        self.assertEqual(spiegel["Time"], "09:15")
        self.assertEqual(spiegel["Archive Plus"], 1)
        html = '''<article class="c-teaser--archive"><a class="c-teaser__badge-link" title="politik"></a>
        <a class="c-teaser__headline-link is-teaser-link" aria-label="Headline" href="/politik/a"></a>
        <span class="c-teaser__date">03.02.2020 | 09:15</span><title>Weltplus Artikel</title></article>'''
        welt = parse_archive(html, "Welt", date(2020, 2, 3))[0]
        self.assertEqual(welt["Headline"], "Headline")
        self.assertEqual(welt["Archive Plus"], 1)

    def test_article_counts_exclude_related_elements(self):
        html = '''<header data-area="intro"><svg id="spon-spplus-flag-l"></svg></header>
        <div class="RichText">Abstract words</div><div data-area="body"><p>one two three</p>
        <div data-area="related_articles">ignore these words</div></div>'''
        result = parse_article(html, "Spiegel")
        self.assertEqual(result["Body Words"], 3)
        self.assertEqual(result["Body Characters"], len("one two three"))
        self.assertEqual(result["News Plus"], 1)
        self.assertEqual(result["Abstract"], "Abstract words")

    def test_missing_body_is_not_zero_and_unsupported_outlet_fails(self):
        result = parse_article("<html></html>", "Welt")
        self.assertIsNone(result["Body Words"])
        self.assertIsNone(result["News Plus"])
        with self.assertRaises(ValueError):
            parse_article("", "Unknown")


if __name__ == "__main__":
    unittest.main()
