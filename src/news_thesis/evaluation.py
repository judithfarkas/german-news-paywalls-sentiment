"""Recalculate historical sentiment evaluation without rerunning any model.

Labels use polarity -1/0/1; German BERT's archived class indices use 0/1/2.
Confusion matrices always follow Negative, Neutral, Positive (reference rows).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = [-1, 0, 1]
LABEL_NAMES = ["Negative", "Neutral", "Positive"]
TEXT_LABELS = {"negative": -1, "negativ": -1, "neutral": 0,
               "positive": 1, "positiv": 1}


def normalize_label(value, encoding="polarity"):
    """Normalize an explicit historical label; unknown/missing labels fail."""
    if encoding not in {"polarity", "bert"}:
        raise ValueError("Encoding must be 'polarity' or 'bert'.")
    if isinstance(value, str):
        value = value.strip().strip("\"'").casefold()
        if value in TEXT_LABELS:
            return TEXT_LABELS[value]
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Boolean values are not sentiment labels.")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise ValueError("Unknown or missing sentiment label.") from None
    allowed = {-1, 0, 1} if encoding == "polarity" else {0, 1, 2}
    if not np.isfinite(numeric) or numeric not in allowed:
        raise ValueError("Sentiment label is outside the declared encoding.")
    return int(numeric) - (1 if encoding == "bert" else 0)


def confusion_from_labels(reference, predictions, reference_encoding="polarity",
                          prediction_encoding="polarity"):
    """Align labels by row, preserving every reference/prediction pair."""
    reference, predictions = list(reference), list(predictions)
    if not reference or len(reference) != len(predictions):
        raise ValueError("Reference and predictions need the same positive length.")
    matrix = np.zeros((3, 3), dtype=int)
    for actual, predicted in zip(reference, predictions):
        row = normalize_label(actual, reference_encoding) + 1
        column = normalize_label(predicted, prediction_encoding) + 1
        matrix[row, column] += 1
    return matrix.tolist()


def classification_metrics(confusion):
    """Compute three-class metrics, assigning zero to undefined class ratios."""
    matrix = np.asarray(confusion, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 3-by-3 confusion matrix.")
    if (matrix < 0).any() or (matrix != np.floor(matrix)).any() or matrix.sum() == 0:
        raise ValueError("Counts must be nonnegative integers with a positive total.")
    correct = np.diag(matrix)
    support, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    precision = np.divide(correct, predicted, out=np.zeros(3), where=predicted != 0)
    recall = np.divide(correct, support, out=np.zeros(3), where=support != 0)
    f1 = np.divide(2 * correct, support + predicted, out=np.zeros(3),
                   where=(support + predicted) != 0)
    return {
        "n": int(matrix.sum()), "label_order": LABEL_NAMES.copy(),
        "confusion": matrix.astype(int).tolist(),
        "accuracy": float(correct.sum() / matrix.sum()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()),
        "class_support": support.astype(int).tolist(),
        "class_precision": precision.tolist(), "class_recall": recall.tolist(),
        "class_f1": f1.tolist(),
    }


def evaluate_csv(path, reference_column, prediction_column,
                 reference_encoding="polarity", prediction_encoding="polarity"):
    """Evaluate a saved private prediction CSV using its declared encodings."""
    frame = pd.read_csv(path)
    missing = {reference_column, prediction_column} - set(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    confusion = confusion_from_labels(frame[reference_column], frame[prediction_column],
                                       reference_encoding, prediction_encoding)
    return classification_metrics(confusion)


def evaluate_counts(path):
    """Reproduce each public historical run from its text-free count matrix."""
    archive = json.loads(Path(path).read_text(encoding="utf-8"))
    if archive.get("label_order") != LABEL_NAMES:
        raise ValueError("Expected Negative, Neutral, Positive count-matrix order.")
    return [{"task": run["task"], "model": run["model"],
             **classification_metrics(run["confusion"])} for run in archive["runs"]]
