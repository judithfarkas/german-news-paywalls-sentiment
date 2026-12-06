"""Fine-tune German BERT, consolidated from the thesis training notebooks.

Historical sources: ``german BERT headline training config.ipynb`` and
``german BERT abstract training config.ipynb``, cells 3, 7-10, and 20.
The baseline used bert-base-german-cased, batch size 8, AdamW at 4e-5,
cross-entropy, and three epochs. It is not an exact reconstruction of the
separate archived model-4 run or its reported scores.

Explicit seeds, device/length settings, split checks, and experiment manifests
are refactoring safeguards. Optional validation is diagnostic only; a supplied
test set is evaluated once after fixed-epoch training, never used for selection.
"""

from dataclasses import asdict, dataclass
import hashlib
from importlib import metadata
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd

from .evaluation import classification_metrics, confusion_from_labels, normalize_label


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str = "bert-base-german-cased"
    epochs: int = 3
    batch_size: int = 8
    learning_rate: float = 4e-5
    max_length: int = 512
    seed: int = 42
    device: str = "auto"
    local_files_only: bool = True
    revision: str = "main"
    dynamic_padding: bool = False
    evaluate_training: bool = False
    log_initial_metrics: bool = False

    def validate(self):
        for name in ["epochs", "batch_size", "max_length"]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(name + " must be a positive integer.")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, cuda, or mps.")


def _read_split(path, text_column, label_column):
    frame = pd.read_csv(path)
    missing = {text_column, label_column} - set(frame.columns)
    if missing:
        raise ValueError("Missing training columns: " + ", ".join(sorted(missing)))
    texts = frame[text_column].tolist()
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Every training/evaluation text must be a nonempty string.")
    identities = [text.strip() for text in texts]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate texts within a split require explicit resolution.")
    labels = [normalize_label(value) + 1 for value in frame[label_column]]
    return texts, labels


def load_splits(train_csv, text_column, label_column, validation_csv=None, test_csv=None):
    """Validate polarity labels and reject exact stripped-text split overlap.

    CSVs must already be split. No new random split or claim of semantic
    deduplication is made; existing historical test reuse is not repaired here.
    """
    paths = {"train": Path(train_csv)}
    paths.update({name: Path(path) for name, path in
                  [("validation", validation_csv), ("test", test_csv)] if path is not None})
    splits = {name: _read_split(path, text_column, label_column) for name, path in paths.items()}
    if set(splits["train"][1]) != {0, 1, 2}:
        raise ValueError("Training data must contain all three sentiment classes.")
    names = list(splits)
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            overlap = set(t.strip() for t in splits[name][0]) & set(t.strip() for t in splits[other][0])
            if overlap:
                raise ValueError("Exact text overlap between " + name + " and " + other + ".")
    return paths, splits


def _loader(texts, labels, tokenizer, config, torch, *, shuffle=False):
    if config.dynamic_padding:
        encoded = tokenizer(texts, padding=False, truncation=True, max_length=config.max_length)
        records = [{"input_ids": ids, "attention_mask": mask, "label": label}
                   for ids, mask, label in zip(encoded["input_ids"], encoded["attention_mask"], labels)]
        def collate(batch):
            padded = tokenizer.pad([{k: v for k, v in row.items() if k != "label"} for row in batch],
                                   padding=True, return_tensors="pt")
            return padded["input_ids"], padded["attention_mask"], torch.tensor([r["label"] for r in batch], dtype=torch.long)
        return torch.utils.data.DataLoader(records, batch_size=config.batch_size, shuffle=shuffle,
            generator=torch.Generator().manual_seed(config.seed), collate_fn=collate)
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=config.max_length,
                        return_tensors="pt")
    dataset = torch.utils.data.TensorDataset(encoded["input_ids"], encoded["attention_mask"],
                                            torch.tensor(labels, dtype=torch.long))
    generator = torch.Generator().manual_seed(config.seed)
    return torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=shuffle,
                                       generator=generator)


def _evaluate(model, loader, device, torch):
    model.eval()
    reference, predicted = [], []
    loss_sum = 0.0
    with torch.no_grad():
        for ids, mask, labels in loader:
            logits = model(ids.to(device), attention_mask=mask.to(device)).logits
            loss_sum += float(torch.nn.functional.cross_entropy(logits, labels.to(device), reduction="sum").item())
            reference.extend(labels.tolist())
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
    counts = confusion_from_labels(reference, predicted, reference_encoding="bert", prediction_encoding="bert")
    metrics = classification_metrics(counts)
    metrics["loss"] = loss_sum / len(reference)
    return metrics


def train_bert(train_csv, output, text_column, label_column, *, validation_csv=None,
               test_csv=None, config=None, model=None, tokenizer=None, cache_dir=None):
    """Train and save a model/tokenizer plus text-free configuration and metrics.

    Pass both model and tokenizer only for local testing or preloaded models.
    Otherwise loading is cache-only unless ``local_files_only=False`` is set.
    The output directory must be absent or empty to prevent accidental reuse.
    """
    config = config or TrainingConfig()
    config.validate()
    paths, splits = load_splits(train_csv, text_column, label_column, validation_csv, test_csv)
    split_metadata = {name: {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n": len(splits[name][0]), "class_support": [splits[name][1].count(i) for i in range(3)]}
        for name, path in paths.items()}
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Use a new or empty experiment output directory.")
    if (model is None) != (tokenizer is None):
        raise ValueError("Supply both a model and tokenizer, or neither.")
    components_supplied = model is not None
    import torch

    random.seed(config.seed)
    np.random.seed(config.seed % (2 ** 32))
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if model is None:
        from transformers import BertForSequenceClassification, BertTokenizer
        tokenizer = BertTokenizer.from_pretrained(config.model_name, local_files_only=config.local_files_only,
            revision=config.revision, cache_dir=cache_dir, use_auth_token=False)
        model = BertForSequenceClassification.from_pretrained(
            config.model_name, num_labels=3, local_files_only=config.local_files_only,
            revision=config.revision, cache_dir=cache_dir, use_auth_token=False, use_safetensors=True,
            id2label={0: "Negative", 1: "Neutral", 2: "Positive"},
            label2id={"Negative": 0, "Neutral": 1, "Positive": 2})
    model.to(device)
    loaders = {name: _loader(*values, tokenizer, config, torch, shuffle=name == "train")
               for name, values in splits.items()}
    train_evaluation_loader = _loader(*splits["train"], tokenizer, config, torch) if config.evaluate_training else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    loss_function = torch.nn.CrossEntropyLoss()
    history = []
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    experiment = {"status": "running", "config": asdict(config), "resolved_device": device,
        "injected_components": components_supplied, "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__, "text_column": text_column,
        "label_column": label_column, "label_encoding": {"-1": 0, "0": 1, "1": 2},
        "history": history, "splits": split_metadata,
        "protocol": "Fixed final-epoch checkpoint; validation is diagnostic only; test evaluated once after all epochs.",
        "loss_definition": "Example-weighted cross-entropy. train_evaluation and validation use eval mode at the same checkpoint; training_loss is the online optimization average.",
        "determinism_note": "Python, NumPy, and Torch seeds fixed. Device kernels may not be bitwise deterministic across hardware or versions."}
    def persist():
        experiment["elapsed_seconds"] = time.monotonic() - started
        temporary = output / "experiment.json.tmp"
        temporary.write_text(json.dumps(experiment, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "experiment.json")
    if config.log_initial_metrics:
        record = {"epoch": 0}
        if train_evaluation_loader is not None:
            record["train_evaluation"] = _evaluate(model, train_evaluation_loader, device, torch)
        if "validation" in loaders:
            record["validation"] = _evaluate(model, loaders["validation"], device, torch)
        history.append(record)
        persist()
        print(json.dumps({"epoch": 0, "validation": record.get("validation", {}).get("macro_f1")}), flush=True)
    for epoch in range(config.epochs):
        model.train()
        loss_sum, seen = 0.0, 0
        for step, (ids, mask, labels) in enumerate(loaders["train"], 1):
            optimizer.zero_grad()
            logits = model(ids.to(device), attention_mask=mask.to(device)).logits
            loss = loss_function(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels)
            seen += len(labels)
            if step % 25 == 0:
                print(json.dumps({"epoch": epoch + 1, "step": step, "steps": len(loaders["train"]),
                    "online_loss": loss_sum / seen, "elapsed_seconds": round(time.monotonic() - started, 1)}), flush=True)
        record = {"epoch": epoch + 1, "training_loss": loss_sum / seen}
        if train_evaluation_loader is not None:
            record["train_evaluation"] = _evaluate(model, train_evaluation_loader, device, torch)
        if "validation" in loaders:
            record["validation"] = _evaluate(model, loaders["validation"], device, torch)
        history.append(record)
        persist()
        print(json.dumps({"epoch_completed": epoch + 1, "training_loss": record["training_loss"],
            "validation_loss": record.get("validation", {}).get("loss"),
            "validation_macro_f1": record.get("validation", {}).get("macro_f1")}), flush=True)
    if "test" in loaders:
        experiment["test"] = _evaluate(model, loaders["test"], device, torch)
    experiment["package_versions"] = {}
    for name in ["torch", "transformers", "numpy", "pandas"]:
        try:
            experiment["package_versions"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            experiment["package_versions"][name] = None
    model.save_pretrained(output, safe_serialization=True) if not components_supplied else model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    experiment["status"] = "completed"
    persist()
    return experiment
