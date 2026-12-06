"""Deterministic cleaning refactored from the final publisher notebooks.

Repeated-preview exclusions apply to Bild and Spiegel only, as in the
historical scripts. Interactive corrections and browser revisits are not
automated here. Article-page Plus flags take precedence over archive flags;
contradictory access flags for repeated URLs require explicit resolution.
"""

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


OUTLETS = {"Bild", "SZ", "Spiegel", "Welt"}
AGENCY = re.compile(r"(?<!\w)(?:dpa|afp|reuters|ap|epd|kna|sid)(?!\w)", re.IGNORECASE)


def combine_csvs(paths):
    """Read selected input files in a reproducible order; never silently skip failures."""
    files = sorted(Path(path) for path in paths)
    if not files:
        raise ValueError("No input CSV files supplied.")
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True)


def infer_agency(source, outlet):
    """Infer known source attributions without substring matches inside names.

    Bild was not assigned agency status in the study. Missing source values
    remain unknown rather than being relabeled as nonagency. This corrects
    the old unbounded 'AP|ap' substring test (for example, inside 'Napoli').
    """
    if outlet not in OUTLETS:
        raise ValueError("Unknown outlet: " + str(outlet))
    if outlet == "Bild" or pd.isna(source) or not str(source).strip():
        return pd.NA
    return int(AGENCY.search(str(source)) is not None)


def clean_articles(frame, outlet=None):
    """Return a clean copy with the original analysis field names.

    Required fields are Link, Headline, Abstract, Body Words, publisher,
    and a Plus flag. Dates can be DateTime or German Date/Time columns.
    Unknown body/agency measurements remain nullable. This is a refactored
    workflow, not a replacement for historical manual corrections.
    """
    data = frame.copy(deep=True)
    if outlet is not None:
        if outlet not in OUTLETS:
            raise ValueError("Unknown outlet: " + str(outlet))
        if "News Website" in data and not data["News Website"].dropna().eq(outlet).all():
            raise ValueError("Input publisher does not match the selected outlet.")
        data["News Website"] = outlet
    required = {"News Website", "Link", "Headline", "Abstract", "Body Words"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError("Missing input columns: " + ", ".join(sorted(missing)))
    if data["News Website"].isna().any() or not set(data["News Website"].unique()) <= OUTLETS:
        raise ValueError("Every row must identify one of the four study outlets.")
    if not any(column in data for column in ["Plus", "News Plus", "Archive Plus"]):
        raise ValueError("Input requires Plus, News Plus, or Archive Plus.")
    for column in ["Plus", "News Plus", "Archive Plus"]:
        if column in data:
            values = pd.to_numeric(data[column], errors="raise")
            if not set(values.dropna().unique()) <= {0, 1}:
                raise ValueError(column + " must be 0, 1, or missing.")
            data[column] = values.astype("Int64")
    flags = data["News Plus"] if "News Plus" in data else data.get("Plus", data.get("Archive Plus"))
    if "Plus" in data:
        flags = flags.fillna(data["Plus"])
    if "Archive Plus" in data:
        flags = flags.fillna(data["Archive Plus"])
    data["Plus"] = flags
    for column in ["Link", "Headline", "Abstract", "Source", "Source Note"]:
        if column in data:
            data[column] = data[column].map(lambda value: value.strip() if isinstance(value, str) else value)
            data[column] = data[column].replace("", pd.NA)
    if data["Link"].isna().any():
        raise ValueError("Article links must not be missing.")
    if data.groupby("Link")["News Website"].nunique().gt(1).any():
        raise ValueError("Repeated article links identify contradictory publishers.")
    conflicts = data.groupby("Link")["Plus"].nunique(dropna=True)
    if conflicts.gt(1).any():
        raise ValueError("Repeated article links have contradictory Plus flags; resolve them before cleaning.")
    if data["Plus"].isna().any():
        raise ValueError("Every article needs a resolved Plus flag.")
    for column in ["Body Words", "Body Characters"]:
        if column in data:
            counts = pd.to_numeric(data[column], errors="raise")
            present = counts.dropna()
            if not np.isfinite(present).all() or (present < 0).any() or (present != present.round()).any():
                raise ValueError(column + " must contain nonnegative integer counts or missing values.")
            data[column] = counts.astype("Int64")
    if "DateTime" in data:
        data["DateTime"] = pd.to_datetime(data["DateTime"], errors="raise")
    elif {"Date", "Time"} <= set(data.columns):
        data["DateTime"] = pd.to_datetime(data["Date"].astype(str) + " " + data["Time"].astype(str),
                                           format="%d.%m.%Y %H:%M", errors="raise")
    else:
        raise ValueError("Input requires DateTime or both Date and Time.")
    if data["DateTime"].isna().any():
        raise ValueError("Publication timestamps must not be missing.")
    if "Theme Tags" in data:
        data["Theme Tags"] = data["Theme Tags"].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
    groups = []
    for publisher, group in data.groupby("News Website", sort=True):
        keep = "last" if publisher == "Bild" else "first"
        group = group.drop_duplicates().copy()
        if publisher == "Welt":
            group = group.assign(_body_known=group["Body Words"].notna()).sort_values(
                "_body_known", ascending=False, kind="stable").drop(columns="_body_known")
        group = group.drop_duplicates("Link", keep=keep)
        if publisher in {"Bild", "Spiegel"}:
            group = group.dropna(subset=["Headline", "Abstract"])
            for preview in ["Headline", "Abstract"]:
                counts = group.groupby(preview)[preview].transform("count")
                group = group.loc[counts.le(2)].drop_duplicates(preview, keep=keep)
        if publisher == "Welt":
            group = group.loc[group["Body Words"].ne(0).fillna(True)]
        if publisher == "Spiegel" and "Body Characters" in group:
            empty_body = group["Body Words"].eq(0) & group["Body Characters"].eq(0)
            group = group.loc[~empty_body.fillna(False)]
        if publisher == "Bild" and "Section" in group:
            group["Section"] = group["Section"].replace({"Ausland": "News"})
        groups.append(group)
    if not groups:
        return data.iloc[0:0].drop(columns=["News Plus", "Archive Plus"], errors="ignore")
    result = pd.concat(groups, ignore_index=True)
    if "News Agency" not in result:
        sources = result.get("Source Note", pd.Series(pd.NA, index=result.index))
        if "Source" in result:
            sources = sources.fillna(result["Source"])
        result["News Agency"] = [infer_agency(value, publisher) for value, publisher in
                                 zip(sources, result["News Website"])]
    agency = pd.to_numeric(result["News Agency"], errors="raise")
    if not set(agency.dropna().unique()) <= {0, 1}:
        raise ValueError("News Agency must be 0, 1, or missing.")
    result["News Agency"] = agency.astype("Int64")
    return result.drop(columns=["News Plus", "Archive Plus"], errors="ignore").sort_values(
        ["DateTime", "News Website", "Link"], kind="stable").reset_index(drop=True)
