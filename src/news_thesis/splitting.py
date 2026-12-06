"""Reconstruct the fixed historical validation split without touching test data.

The original notebook selected 20% of the 1,338 training articles with
``train_test_split(test_size=.2, random_state=42)``. NumPy's legacy permutation
reproduces those exact row indices. The same article rows are used for the
headline and abstract tasks; this is not a newly optimized or stratified split.
"""

import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import normalize_label

TASKS = {"headlines": ("Headline", "Headline Score"),
         "abstracts": ("Abstract", "Abstract Score")}


def _read(path):
    raw = Path(path).read_bytes()
    return pd.read_csv(BytesIO(raw)), raw


def _check(frame, text, label):
    if not {text, label} <= set(frame.columns) or frame.empty:
        raise ValueError("A nonempty CSV with the declared text and label columns is required.")
    values = frame[text]
    if values.isna().any() or not values.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("Texts must be present and nonempty.")
    if values.str.strip().duplicated().any():
        raise ValueError("Duplicate texts require explicit resolution before splitting.")
    return [normalize_label(value) for value in frame[label]]


def _support(frame, label):
    labels = pd.Series([normalize_label(value) for value in frame[label]])
    return {str(value): int(labels.eq(value).sum()) for value in [-1, 0, 1]}


def _verify_pairing(headlines, abstracts, reference):
    """Use the original joint annotation table to verify article identity and order."""
    required = {"Headline", "Abstract", "Headline Score", "Abstract Score", "Link"}
    if not required <= set(reference.columns):
        raise ValueError("The joint reference must contain both texts, both labels, and article links.")
    if reference["Headline"].isna().any() or not reference["Headline"].is_unique:
        raise ValueError("The joint reference needs unique, present headlines.")
    if reference["Link"].isna().any() or not reference["Link"].is_unique:
        raise ValueError("The joint reference needs unique, present article links.")
    if len(headlines) != len(abstracts):
        raise ValueError("The two tasks do not have matching article counts.")
    lookup = reference.set_index("Headline")
    positions = lookup.index.get_indexer(headlines["Headline"])
    if (positions < 0).any():
        raise ValueError("Some training/test headlines are absent from the joint reference.")
    matched = lookup.iloc[positions].reset_index()
    if not matched["Abstract"].reset_index(drop=True).equals(abstracts["Abstract"].reset_index(drop=True)):
        raise ValueError("Headline and abstract rows are not paired to the same articles.")
    for text, label in TASKS.values():
        actual = headlines if text == "Headline" else abstracts
        if [normalize_label(value) for value in actual[label]] != [normalize_label(value) for value in matched[label]]:
            raise ValueError("Task labels do not match the original joint reference.")
    return set(matched["Link"])


def prepare_splits(source_dir, output_dir, validation_reference=None, *, pairing_reference=None):
    """Write six private CSVs and a text-free provenance manifest.

    The four original train/test files remain unchanged. Test files are copied
    byte-for-byte. The destination must be absent or empty. A joint annotation
    CSV proves headline/abstract correspondence rather than assuming row order.
    By default it is ``source_dir.parent/final_sentiment_testset.csv``.
    """
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError("Use an absent or empty split output directory.")
    pairing_reference = Path(pairing_reference) if pairing_reference else source_dir.parent / "final_sentiment_testset.csv"
    frames, raw_files, source_records = {}, {}, {}
    for stem, (text, label) in TASKS.items():
        for split in ["train", "test"]:
            name = stem + "_" + split + ".csv"
            frame, raw = _read(source_dir / name)
            _check(frame, text, label)
            frames[(stem, split)], raw_files[name] = frame, raw
            source_records[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "n": len(frame)}
    joint, joint_raw = _read(pairing_reference)
    source_records[pairing_reference.name] = {"sha256": hashlib.sha256(joint_raw).hexdigest(), "n": len(joint)}
    train_ids = _verify_pairing(frames[("headlines", "train")], frames[("abstracts", "train")], joint)
    test_ids = _verify_pairing(frames[("headlines", "test")], frames[("abstracts", "test")], joint)
    if train_ids & test_ids:
        raise ValueError("An article occurs in both the original train and test sets.")
    n = len(frames[("headlines", "train")])
    n_validation = int(np.ceil(n * .2))
    order = np.random.RandomState(42).permutation(n)
    positions = {"train": order[n_validation:], "val": order[:n_validation]}
    if not len(positions["train"]) or not len(positions["val"]):
        raise ValueError("Insufficient records for a nonempty 80/20 split.")
    if validation_reference is not None:
        saved, saved_raw = _read(validation_reference)
        _check(saved, "Headline", "Headline Score")
        expected = frames[("headlines", "train")].iloc[positions["val"]].reset_index(drop=True)
        if saved["Headline"].tolist() != expected["Headline"].tolist() or [normalize_label(v) for v in saved["Headline Score"]] != [normalize_label(v) for v in expected["Headline Score"]]:
            raise ValueError("The saved validation reference does not match the fixed historical split.")
        source_records[Path(validation_reference).name] = {"sha256": hashlib.sha256(saved_raw).hexdigest(), "n": len(saved)}
    output_frames, overlaps = {}, {}
    for stem, (text, label) in TASKS.items():
        original_train = frames[(stem, "train")]
        for split, indices in positions.items():
            output_frames[(stem, split)] = original_train.iloc[indices].reset_index(drop=True)
        output_frames[(stem, "test")] = frames[(stem, "test")]
        if any(count == 0 for count in _support(output_frames[(stem, "train")], label).values()):
            raise ValueError("The training partition must retain all three classes.")
        identities = {split: set(output_frames[(stem, split)][text].str.strip()) for split in ["train", "val", "test"]}
        overlaps[stem] = {a + "__" + b: len(identities[a] & identities[b])
                          for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
        if any(overlaps[stem].values()):
            raise ValueError("An exact text occurs across output splits.")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_records = {}
    for (stem, split), frame in output_frames.items():
        name = stem + "_" + split + ".csv"
        path = output_dir / name
        if split == "test":
            path.write_bytes(raw_files[name])
        else:
            frame.to_csv(path, index=False)
        output_records[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                "n": len(frame), "class_support_polarity": _support(frame, TASKS[stem][1])}
    manifest = {
        "method": "Original fixed random 80/20 split of the training articles; same row indices for both tasks.",
        "random_state": 42, "stratified": False,
        "validation_reference_verified": validation_reference is not None,
        "pairing_verified": "Both texts and labels matched through unique article links in the original joint consensus CSV.",
        "test_preserved_byte_for_byte": True,
        "training_row_indices_sha256": hashlib.sha256(positions["train"].astype("<i8").tobytes()).hexdigest(),
        "validation_row_indices_sha256": hashlib.sha256(positions["val"].astype("<i8").tobytes()).hexdigest(),
        "sources": source_records, "outputs": output_records, "exact_stripped_text_overlap": overlaps,
        "limitation": "These historical test sets were reused in the thesis development. This rerun does not create a new independent blind benchmark or establish semantic deduplication.",
    }
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
