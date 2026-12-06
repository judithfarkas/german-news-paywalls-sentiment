"""Descriptive analyses consolidated from chapters 6 and 7 of the thesis archive.

Replaces separate outlet, publication-time, section, and article-length notebooks.
All shares are within the observed analysis sample, not population estimates.
"""

import pandas as pd


def summarize_articles(frame, group_by=("News Website", "Plus")):
    """Length quantiles and exact sentiment counts, retaining agency missingness."""
    group_by = list(group_by)
    columns = ["outlet" if c == "News Website" else "plus" if c == "Plus" else c for c in group_by]
    values = ["n", "median_words", "q25_words", "q75_words", "agency_known", "agency_articles"]
    labels = [task.lower() + "_" + label for task in ["Headline", "Abstract"]
              for label in ["negative", "neutral", "positive"]]
    rows = []
    grouper = group_by[0] if len(group_by) == 1 else group_by
    for key, group in frame.groupby(grouper, sort=True, dropna=False):
        keys = key if isinstance(key, tuple) else (key,)
        row = dict(zip(columns, keys))
        row.update(n=len(group), median_words=float(group["Body Words"].median()),
                   q25_words=float(group["Body Words"].quantile(.25)),
                   q75_words=float(group["Body Words"].quantile(.75)),
                   agency_known=int(group["News Agency"].notna().sum()),
                   agency_articles=int(group["News Agency"].eq(1).sum()))
        for task in ["Headline", "Abstract"]:
            for value, label in [(-1, "negative"), (0, "neutral"), (1, "positive")]:
                row[task.lower() + "_" + label] = int(group[task + " Sentiment"].eq(value).sum())
        rows.append(row)
    return pd.DataFrame(rows, columns=columns + values + labels)


def publication_counts(frame, frequency="month"):
    """Counts by outlet/access tier and year, month, weekday, or four-hour window."""
    dates = pd.to_datetime(frame["DateTime"], errors="raise")
    if dates.isna().any():
        raise ValueError("Publication dates cannot be missing.")
    periods = {
        "year": dates.dt.year,
        "month": dates.dt.to_period("M").astype(str),
        "weekday": dates.dt.dayofweek,  # Monday=0, Sunday=6.
        "day_period": (dates.dt.hour // 4) * 4,  # Window start hour: 0, 4, ..., 20.
    }
    if frequency not in periods:
        raise ValueError("frequency must be year, month, weekday, or day_period")
    grouped = frame[["News Website", "Plus"]].assign(**{frequency: periods[frequency]})
    return grouped.groupby(["News Website", frequency, "Plus"]).size().rename("n").reset_index().rename(
        columns={"News Website": "outlet", "Plus": "plus"})


def build_tables(frame):
    """Build the shared inputs for formal-characteristic and sentiment figures."""
    tables = {
        "outlet_summary": summarize_articles(frame),
        "pooled_summary": summarize_articles(frame, ("Plus",)),
        "nonagency_summary": summarize_articles(frame.loc[frame["News Agency"].eq(0)]),
        "annual_counts": publication_counts(frame, "year"),
        "monthly_counts": publication_counts(frame, "month"),
        "weekday_counts": publication_counts(frame, "weekday"),
        "day_period_counts": publication_counts(frame, "day_period"),
    }
    if "Section" in frame:
        tables["section_counts"] = frame.groupby(["News Website", "Section", "Plus"], dropna=False).size().rename(
            "n").reset_index().rename(columns={"News Website": "outlet", "Section": "section", "Plus": "plus"})
    return tables
