"""Text-free public release: article links, metadata, and labels for rehydration.

Only whitelisted columns are written. Headlines, abstracts, theme tags, and
author/source strings never leave the private inputs. Outputs are gzip/CSV
files with fixed headers so the same inputs always give identical bytes.
"""

import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

from .dataset import OUTLETS, read_articles
from .evaluation import normalize_label

SAMPLE_COLUMNS = ["Link", "News Website", "DateTime", "Section", "Plus", "News Agency", "Body Words",
                  "Headline Sentiment", "Abstract Sentiment"]
GOLD_COLUMNS = ["Link", "News Website", "Headline Score", "Abstract Score", "BERT Split"]
CORPUS_COLUMNS = ["Link", "News Website", "DateTime", "Section", "Plus", "Body Words", "Stage", "In Sample"]
SPLITS = {"train": "train", "val": "validation", "test": "test"}
TIMESTAMP = "%Y-%m-%d %H:%M:%S"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(frame, path, columns):
    """Write exactly the whitelisted columns; gzip without a timestamp for stable bytes."""
    if list(frame.columns) != columns:
        raise ValueError("Refusing to write columns outside the release whitelist.")
    data = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    path = Path(path)
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)
    return {"rows": len(frame), "sha256": _sha256(path)}


def _links(frame, name):
    links = frame["Link"].map(lambda value: value.strip() if isinstance(value, str) else value)
    if links.isna().any() or not links.str.startswith("http").all():
        raise ValueError(name + ": every row needs an http(s) article link.")
    return links


def sample_release(frame):
    """Analysis sample without text; `news-thesis analyze` accepts the result unchanged."""
    result = frame.loc[:, SAMPLE_COLUMNS].copy()
    result["DateTime"] = pd.to_datetime(result["DateTime"]).dt.strftime(TIMESTAMP)
    result["News Agency"] = result["News Agency"].astype("Int64")
    result["Body Words"] = result["Body Words"].astype("Int64")
    return result.sort_values(["DateTime", "News Website", "Link"], kind="stable").reset_index(drop=True)


def split_assignments(split_dir, gold):
    """Map each human-coded article to the BERT split that `prepare-splits` wrote."""
    lookup = dict(zip(gold["Headline"].str.strip(), gold["Link"]))
    assigned = {}
    for split, label in SPLITS.items():
        rows = pd.read_csv(Path(split_dir) / ("headlines_" + split + ".csv"))
        for headline in rows["Headline"].str.strip():
            link = lookup.get(headline)
            if link is None:
                raise ValueError("A " + label + " headline is absent from the gold standard.")
            if link in assigned:
                raise ValueError("An article is assigned to more than one BERT split.")
            assigned[link] = label
    if len(assigned) != len(gold):
        raise ValueError("Every gold-standard article needs exactly one BERT split.")
    return assigned


def gold_release(gold, split_dir):
    """Consensus human labels (polarity -1/0/1) with the historical BERT split."""
    if not gold["Headline"].is_unique or not gold["Link"].is_unique:
        raise ValueError("The gold standard needs unique headlines and links.")
    gold = gold.assign(Link=_links(gold, "gold standard"))
    if not set(gold["News Website"]) <= set(OUTLETS):
        raise ValueError("Unknown outlet in the gold standard.")
    assigned = split_assignments(split_dir, gold)
    result = pd.DataFrame({
        "Link": gold["Link"], "News Website": gold["News Website"],
        "Headline Score": [normalize_label(v) for v in gold["Headline Score"]],
        "Abstract Score": [normalize_label(v) for v in gold["Abstract Score"]],
        "BERT Split": gold["Link"].map(assigned),
    })
    return result.sort_values(["BERT Split", "News Website", "Link"], kind="stable").reset_index(drop=True)


def _outlet_rows(path, stage):
    """Read one outlet file; DateTime or German Date/Time; unknown values stay empty."""
    frame = pd.read_csv(path)
    outlets = set(frame["News Website"].dropna())
    if len(outlets) != 1 or not outlets <= set(OUTLETS) or frame["News Website"].isna().any():
        raise ValueError(Path(path).name + ": each corpus file must contain exactly one study outlet.")
    if "DateTime" in frame:
        dates = pd.to_datetime(frame["DateTime"], errors="raise" if stage == "cleaned" else "coerce")
    else:
        dates = pd.to_datetime(frame["Date"].astype(str) + " " + frame["Time"].astype(str),
                               format="%d.%m.%Y %H:%M", errors="coerce")
    if stage == "cleaned" and dates.isna().any():
        raise ValueError(Path(path).name + ": cleaned files need every publication timestamp.")
    return pd.DataFrame({
        "Link": _links(frame, Path(path).name), "News Website": frame["News Website"],
        "DateTime": dates.dt.strftime(TIMESTAMP), "Section": frame.get("Section"),
        "Plus": pd.to_numeric(frame["Plus"], errors="raise").astype("Int64"),
        "Body Words": pd.to_numeric(frame["Body Words"], errors="raise").astype("Int64"),
        "Stage": stage,
    })


def corpus_release(cleaned_paths, raw_paths, sample_links):
    """All collected links: final outlet datasets as `cleaned`, others as deduplicated `raw`."""
    cleaned = [_outlet_rows(path, "cleaned") for path in sorted(map(Path, cleaned_paths))]
    raw = [_outlet_rows(path, "raw") for path in sorted(map(Path, raw_paths))]
    cleaned = pd.concat(cleaned, ignore_index=True) if cleaned else pd.DataFrame(columns=CORPUS_COLUMNS[:-1])
    raw = pd.concat(raw, ignore_index=True) if raw else pd.DataFrame(columns=CORPUS_COLUMNS[:-1])
    if set(cleaned["News Website"]) & set(raw["News Website"]):
        raise ValueError("An outlet cannot be released as both cleaned and raw.")
    if cleaned["Link"].duplicated().any():
        raise ValueError("Cleaned outlet datasets must have unique links.")
    raw_rows = len(raw)
    raw = raw.drop_duplicates("Link", keep="first")
    corpus = pd.concat([cleaned, raw], ignore_index=True)
    if corpus["Link"].duplicated().any():
        raise ValueError("A link is attributed to more than one outlet.")
    missing = set(sample_links) - set(corpus["Link"])
    if missing:
        raise ValueError("{} sample links are absent from the corpus files.".format(len(missing)))
    corpus["In Sample"] = corpus["Link"].isin(set(sample_links)).astype(int)
    corpus = corpus.sort_values(["News Website", "DateTime", "Link"], kind="stable", na_position="last")
    return corpus.reset_index(drop=True)[CORPUS_COLUMNS], raw_rows - len(raw)


def export_release(sample, gold, split_dir, cleaned, raw, output):
    """Write the three release tables and a manifest; inputs are only read."""
    output = Path(output)
    inputs = [Path(sample), Path(gold)] + [Path(p) for p in cleaned] + [Path(p) for p in raw]
    output.mkdir(parents=True, exist_ok=True)
    if any(p.resolve().parent == output.resolve() for p in inputs):
        raise ValueError("Write the release to a directory that holds none of its inputs.")
    sample_frame = read_articles(sample)
    sample_table = sample_release(sample_frame)
    gold_table = gold_release(pd.read_csv(gold), split_dir)
    corpus_table, raw_duplicates = corpus_release(cleaned, raw, sample_table["Link"])
    outputs = {
        "corpus_links.csv.gz": _write(corpus_table, output / "corpus_links.csv.gz", CORPUS_COLUMNS),
        "sample_labels.csv.gz": _write(sample_table, output / "sample_labels.csv.gz", SAMPLE_COLUMNS),
        "gold_labels.csv": _write(gold_table, output / "gold_labels.csv", GOLD_COLUMNS),
    }
    split_manifest = Path(split_dir) / "split_manifest.json"
    stages = corpus_table.groupby(["News Website", "Stage"]).size()
    manifest = {
        "outputs": outputs,
        "inputs": {"sample": {"file": Path(sample).name, "sha256": _sha256(sample)},
                   "gold": {"file": Path(gold).name, "sha256": _sha256(gold)},
                   "split_manifest_sha256": _sha256(split_manifest) if split_manifest.exists() else None,
                   "cleaned": [{"file": p.name, "sha256": _sha256(p)} for p in sorted(map(Path, cleaned))],
                   "raw": [{"file": p.name, "sha256": _sha256(p)} for p in sorted(map(Path, raw))]},
        "corpus_links_by_outlet_and_stage": {"{} {}".format(*key): int(n) for key, n in stages.items()},
        "raw_duplicate_links_dropped": int(raw_duplicates),
        "sample_links_in_corpus": int(corpus_table["In Sample"].sum()),
        "gold_links_in_sample": int(gold_table["Link"].isin(set(sample_table["Link"])).sum()),
        "bert_split_counts": gold_table["BERT Split"].value_counts().sort_index().astype(int).to_dict(),
        "columns": {"corpus_links.csv.gz": CORPUS_COLUMNS, "sample_labels.csv.gz": SAMPLE_COLUMNS,
                    "gold_labels.csv": GOLD_COLUMNS},
        "text_note": "No headlines, abstracts, article text, theme tags, or author/source strings. URL slugs contain words chosen by the publishers.",
        "stage_note": "cleaned = rows of the cleaned outlet datasets passed as --cleaned. raw = deduplicated collected links for outlets whose cleaned list was not preserved; not the study corpus.",
        "label_note": "Polarity labels: -1 negative, 0 neutral, 1 positive. Sample labels are historical machine labels; gold labels are the joint human consensus.",
        "access_note": "Plus=1 is the publisher marker. Links may have changed or become unavailable since collection.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
