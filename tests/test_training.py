"""Offline checks for the refactored trainer; no pretrained model is downloaded."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from news_thesis.training import TrainingConfig, load_splits, train_bert

try:
    import torch
except ImportError:
    torch = None


def write_split(path, prefix, labels=(-1, 0, 1)):
    pd.DataFrame({"Headline": [prefix + " text " + str(i) for i in range(len(labels))],
                  "Headline Score": labels}).to_csv(path, index=False)


class SplitTests(unittest.TestCase):
    def test_historical_training_defaults_and_invalid_config(self):
        config = TrainingConfig()
        self.assertEqual((config.model_name, config.batch_size, config.learning_rate, config.epochs),
                         ("bert-base-german-cased", 8, 4e-5, 3))
        for config in [TrainingConfig(epochs=0), TrainingConfig(batch_size=True),
                       TrainingConfig(learning_rate=float("nan")), TrainingConfig(max_length=0)]:
            with self.assertRaises(ValueError):
                config.validate()

    def test_explicit_polarity_encoding_and_disjoint_splits(self):
        with TemporaryDirectory() as directory:
            train, test = Path(directory) / "train.csv", Path(directory) / "test.csv"
            write_split(train, "train")
            write_split(test, "test")
            _, splits = load_splits(train, "Headline", "Headline Score", test_csv=test)
            self.assertEqual(splits["train"][1], [0, 1, 2])
            frame = pd.read_csv(test)
            frame.loc[0, "Headline"] = "  train text 0  "
            frame.to_csv(test, index=False)
            with self.assertRaisesRegex(ValueError, "overlap"):
                load_splits(train, "Headline", "Headline Score", test_csv=test)

    def test_missing_invalid_and_duplicate_training_rows_fail(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            for texts, labels in [(["a", "a", "c"], [-1, 0, 1]),
                                  (["a", "b", "c"], [-1, 0, 2]),
                                  (["a", None, "c"], [-1, 0, 1]),
                                  (["a", "b", "c"], [-1, 0, 0])]:
                pd.DataFrame({"Headline": texts, "Headline Score": labels}).to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    load_splits(path, "Headline", "Headline Score")


@unittest.skipIf(torch is None, "Optional training dependencies are not installed")
class TrainingLoopTests(unittest.TestCase):
    def test_local_training_updates_weights_and_saves_traceable_metrics(self):
        class Tokenizer:
            def __call__(self, texts, *, padding, truncation, max_length, return_tensors):
                self.arguments = (padding, truncation, max_length, return_tensors)
                ids = torch.tensor([[sum(map(ord, text)) % 15 + 1, 0] for text in texts])
                return {"input_ids": ids, "attention_mask": ids.ne(0).long()}

            def save_pretrained(self, directory):
                (Path(directory) / "tokenizer.json").write_text("{}")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(16, 4)
                self.classifier = torch.nn.Linear(4, 3)

            def forward(self, input_ids, attention_mask):
                embedded = self.embedding(input_ids)
                mask = attention_mask.unsqueeze(-1)
                hidden = (embedded * mask).sum(dim=1) / mask.sum(dim=1)
                return SimpleNamespace(logits=self.classifier(hidden))

            def save_pretrained(self, directory):
                torch.save(self.state_dict(), Path(directory) / "model.bin")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ["train", "validation", "test"]:
                write_split(root / (name + ".csv"), name)
            torch.manual_seed(12)
            model, tokenizer = Model(), Tokenizer()
            before = model.classifier.weight.detach().clone()
            config = TrainingConfig(epochs=1, batch_size=2, max_length=4, learning_rate=.01, device="cpu")
            result = train_bert(root / "train.csv", root / "model", "Headline", "Headline Score",
                validation_csv=root / "validation.csv", test_csv=root / "test.csv", config=config,
                model=model, tokenizer=tokenizer)
            self.assertFalse(torch.equal(before, model.classifier.weight))
            self.assertEqual(tokenizer.arguments, (True, True, 4, "pt"))
            self.assertEqual(result["test"]["class_support"], [1, 1, 1])
            self.assertEqual(result["history"][0]["validation"]["n"], 3)
            self.assertEqual(result["splits"]["train"]["n"], 3)
            self.assertEqual(len(result["splits"]["test"]["sha256"]), 64)
            stored = json.loads((root / "model/experiment.json").read_text())
            self.assertEqual(stored["config"]["epochs"], 1)
            self.assertTrue(stored["injected_components"])
            self.assertEqual(stored["model_class"], "Model")
            self.assertNotIn(directory, (root / "model/experiment.json").read_text())
            self.assertTrue((root / "model/model.bin").is_file())
            with self.assertRaises(FileExistsError):
                train_bert(root / "train.csv", root / "model", "Headline", "Headline Score",
                           config=config, model=model, tokenizer=tokenizer)


if __name__ == "__main__":
    unittest.main()
