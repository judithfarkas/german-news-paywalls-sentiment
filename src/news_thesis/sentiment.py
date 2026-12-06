"""Refactored final GPT labeling workflow; model/API access is explicit opt-in.

The German system prompt is retained from the original final notebooks.
Historical private fine-tuned model IDs and credentials are never embedded.
"""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import pandas as pd

from .evaluation import normalize_label

SYSTEM_PROMPT = "Klassifiziere das Sentiment dieses Textes"
GERMAN_LABELS = {-1: "negativ", 0: "neutral", 1: "positiv"}


def _texts(frame, column):
    if column not in frame:
        raise ValueError("Missing text column: " + column)
    texts = frame[column].tolist()
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Every text must be a nonempty string.")
    return texts


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def write_training_jsonl(frame, destination, text_column, label_column):
    """Export labeled examples in the original chat fine-tuning message format.

    This only prepares a local file; it does not upload data or start training.
    """
    texts = _texts(frame, text_column)
    if label_column not in frame:
        raise ValueError("Missing label column: " + label_column)
    labels = [normalize_label(value) for value in frame[label_column]]
    examples = [{"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
        {"role": "assistant", "content": GERMAN_LABELS[label]},
    ]} for text, label in zip(texts, labels)]
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")
    return len(examples)


def make_openai_predictor(client, model):
    """Adapt an explicitly supplied current SDK client and model to a predictor.

    Caller creates the client using their own environment credentials. Keeping
    Chat Completions preserves the interface of the study's fine-tuned models.
    API reference: https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Supply an accessible model explicitly.")

    def predict(text):
        response = client.chat.completions.create(model=model, messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ])
        return normalize_label(response.choices[0].message.content)

    return predict


def classify_csv(source, destination, text_column, predictor, *, run_id,
                 checkpoint_every=25):
    """Classify in row order, safely resuming successful labels after failure.

    The predictor is a callable returning a declared sentiment label. Checkpoints
    bind to the entire input file and caller-supplied run/model identifier, so a
    changed dataset or configuration cannot silently reuse another run's labels.
    Duplicate texts remain separate rows. Invalid outputs fail; no neutral labels
    are invented. This is a single-writer workflow for private source data.
    """
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Use a separate output; the source is never overwritten.")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("Supply a run_id describing the model/configuration.")
    if not isinstance(checkpoint_every, int) or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be a positive integer.")
    frame = pd.read_csv(source)
    texts = _texts(frame, text_column)
    checkpoint = destination.with_suffix(destination.suffix + ".checkpoint.json")
    identity = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "text_column": text_column, "run_id": run_id}
    state = {**identity, "predictions": []}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if any(state.get(key) != value for key, value in identity.items()):
            raise ValueError("Checkpoint belongs to different data or configuration.")
        if not isinstance(state.get("predictions"), list) or len(state["predictions"]) > len(texts):
            raise ValueError("Invalid checkpoint prediction count.")
        state["predictions"] = [normalize_label(v) for v in state["predictions"]]
    elif destination.exists():
        raise FileExistsError("Output exists without a matching checkpoint.")
    predictions = state["predictions"]
    try:
        for text in texts[len(predictions):]:
            predictions.append(normalize_label(predictor(text)))
            if len(predictions) % checkpoint_every == 0:
                _atomic_json(checkpoint, state)
    finally:
        _atomic_json(checkpoint, state)
    result = frame.assign(Sentiment=predictions)
    temporary = destination.with_name(destination.name + ".tmp")
    result.to_csv(temporary, index=False)
    os.replace(temporary, destination)
    return result
