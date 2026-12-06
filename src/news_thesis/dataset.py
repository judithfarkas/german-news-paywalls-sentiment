"""Validated CSV input and aggregate output, replacing notebook-specific paths."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUTLETS = ["Bild", "SZ", "Spiegel", "Welt"]
CORE_COLUMNS = ["News Website", "DateTime", "Plus", "News Agency", "Body Words", "Link"]


def validate_articles(frame, *, require_sentiment=True):
    """Check analysis inputs; missing agency values remain explicitly unknown."""
    required = CORE_COLUMNS + (["Headline Sentiment", "Abstract Sentiment"] if require_sentiment else [])
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("The article dataset is empty.")
    links = frame["Link"]
    if links.isna().any() or links.astype(str).str.strip().eq("").any() or links.duplicated().any():
        raise ValueError("Article links must be present and unique; clean duplicates first.")
    if frame["News Website"].isna().any() or not set(frame["News Website"]) <= set(OUTLETS):
        raise ValueError("Unknown or missing news outlet.")
    domains = {"Plus": {0, 1}}
    if require_sentiment:
        domains.update({"Headline Sentiment": {-1, 0, 1}, "Abstract Sentiment": {-1, 0, 1}})
    for name, allowed in domains.items():
        if frame[name].isna().any() or not set(frame[name]) <= allowed:
            raise ValueError("Invalid or missing values in " + name)
    if not set(frame["News Agency"].dropna()) <= {0, 1}:
        raise ValueError("News Agency must be 0, 1, or missing.")
    words = frame["Body Words"]
    if not pd.api.types.is_numeric_dtype(words) or not np.isfinite(words).all():
        raise ValueError("Body Words must contain finite numeric counts.")
    if (words < 0).any() or (words != words.round()).any():
        raise ValueError("Body Words must be nonnegative integer counts.")
    dates = pd.to_datetime(frame["DateTime"], errors="raise")
    if dates.isna().any():
        raise ValueError("Publication dates cannot be missing.")
    if not dates.dt.year.between(2019, 2022).all():
        raise ValueError("The documented study covers publications from 2019 through 2022.")
    for task in ["Headline", "Abstract"]:
        legacy = task + " Emotionality"
        sentiment = task + " Sentiment"
        if legacy in frame and sentiment in frame and not frame[legacy].eq(frame[sentiment].abs()).all():
            raise ValueError(legacy + " is inconsistent with the historical absolute-sentiment coding.")


def read_articles(path, *, require_sentiment=True):
    frame = pd.read_csv(path)
    validate_articles(frame, require_sentiment=require_sentiment)
    frame["DateTime"] = pd.to_datetime(frame["DateTime"])
    return frame


def export_analysis(source, output):
    """Write text-free tables; keep the private source CSV untouched."""
    from .analysis import build_tables

    source, output = Path(source), Path(output)
    frame = read_articles(source)
    tables = build_tables(frame)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / (name + ".csv")).resolve() == source.resolve() for name in tables):
        raise ValueError("The output would overwrite the source CSV.")
    for name, table in tables.items():
        table.to_csv(output / (name + ".csv"), index=False)
    dates = frame["DateTime"]
    manifest = {
        "source_file": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "sample_articles": len(frame), "original_study_articles": 661450,
        "date_start": str(dates.min().date()), "date_end": str(dates.max().date()),
        "plus_articles": int(frame["Plus"].sum()),
        "unique_article_links": int(frame["Link"].nunique()),
        "zero_body_word_counts": int(frame["Body Words"].eq(0).sum()),
        "maximum_body_word_count": int(frame["Body Words"].max()),
        "missing_agency_by_outlet": frame["News Agency"].isna().groupby(frame["News Website"]).sum().astype(int).to_dict(),
        "sample_note": "Historical constructed sentiment sample; SZ agency articles were downsampled. Not representative of the full study.",
        "access_note": "Plus=1 denotes the publisher marker. Standard (Plus=0) may include metered access.",
        "sentiment_note": "Historical machine labels. Non-neutral means negative or positive, not emotional intensity.",
        "export_note": "Group statistics only; no article text, links, or exact publication timestamps.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
