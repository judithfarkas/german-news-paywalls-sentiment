"""Regression checks for historical label semantics and resumable classification."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from news_thesis.evaluation import (classification_metrics, confusion_from_labels,
                                    evaluate_csv, normalize_label)
from news_thesis.sentiment import (SYSTEM_PROMPT, classify_csv,
                                  make_openai_predictor, write_training_jsonl)


class EvaluationTests(unittest.TestCase):
    def test_encodings_are_explicit_and_unknown_labels_fail(self):
        self.assertEqual([normalize_label(x) for x in ["negativ", "neutral", "positive"]], [-1, 0, 1])
        self.assertEqual([normalize_label(x, "bert") for x in [0, 1, 2]], [-1, 0, 1])
        self.assertEqual(normalize_label(0), 0)
        for value in [None, np.nan, np.inf, "mixed", True, 1.5, 2]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_label(value)

    def test_historical_gpt_metrics_and_rare_class_recall(self):
        matrix = [[97, 51, 0], [15, 269, 2], [0, 7, 6]]
        report = classification_metrics(matrix)
        self.assertEqual(report["n"], 447)
        self.assertEqual(report["class_support"], [148, 286, 13])
        self.assertAlmostEqual(report["accuracy"], 372 / 447)
        self.assertAlmostEqual(report["macro_f1"], 0.7317444382697237)
        self.assertAlmostEqual(report["class_recall"][2], 6 / 13)

    def test_hand_calculated_metrics_and_absent_classes(self):
        report = classification_metrics([[3, 1, 0], [1, 2, 0], [0, 1, 2]])
        self.assertAlmostEqual(report["accuracy"], .7)
        self.assertAlmostEqual(report["macro_f1"], (.75 + 4 / 7 + .8) / 3)
        absent = classification_metrics([[0, 0, 0], [0, 5, 0], [0, 0, 0]])
        self.assertEqual(absent["accuracy"], 1)
        self.assertAlmostEqual(absent["macro_f1"], 1 / 3)

    def test_invalid_matrices_and_misaligned_predictions_fail(self):
        for matrix in [[[1, 0], [0, 1]], np.zeros((3, 3)),
                       [[1.5, 0, 0], [0, 1, 0], [0, 0, 1]],
                       [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]]:
            with self.assertRaises(ValueError):
                classification_metrics(matrix)
        for actual, predicted in [([], []), ([-1, 0], [0])]:
            with self.assertRaises(ValueError):
                confusion_from_labels(actual, predicted)

    def test_csv_evaluation_maps_bert_and_german_predictions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.csv"
            pd.DataFrame({"reference": [0, 1, 2], "prediction": ["negativ", "neutral", "positiv"]}).to_csv(path, index=False)
            report = evaluate_csv(path, "reference", "prediction", reference_encoding="bert")
            self.assertEqual(report["confusion"], np.eye(3, dtype=int).tolist())
            self.assertEqual(report["accuracy"], 1)


class SentimentTests(unittest.TestCase):
    def test_export_preserves_original_prompt_and_all_rows(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "training.jsonl"
            frame = pd.DataFrame({"text": ["Example one", "Example one"], "label": [-1, 1]})
            self.assertEqual(write_training_jsonl(frame, path, "text", "label"), 2)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows[0]["messages"][0]["content"], SYSTEM_PROMPT)
            self.assertEqual([r["messages"][2]["content"] for r in rows], ["negativ", "positiv"])

    def test_checkpoint_resume_keeps_order_and_duplicate_rows(self):
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / "source.csv", Path(directory) / "output.csv"
            pd.DataFrame({"text": ["same", "same", "third"], "id": [1, 2, 3]}).to_csv(source, index=False)
            values = iter(["negativ", RuntimeError("interrupted")])

            def interrupted(text):
                value = next(values)
                if isinstance(value, Exception):
                    raise value
                return value

            with self.assertRaises(RuntimeError):
                classify_csv(source, output, "text", interrupted, run_id="test")
            received = []

            def resumed(text):
                received.append(text)
                return "positiv"

            result = classify_csv(source, output, "text", resumed, run_id="test")
            self.assertEqual(received, ["same", "third"])
            self.assertEqual(result.Sentiment.tolist(), [-1, 1, 1])
            self.assertEqual(result.id.tolist(), [1, 2, 3])
            self.assertEqual(pd.read_csv(source).columns.tolist(), ["text", "id"])

    def test_invalid_predictions_and_changed_run_never_become_neutral(self):
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / "source.csv", Path(directory) / "output.csv"
            pd.DataFrame({"text": ["example"]}).to_csv(source, index=False)
            with self.assertRaises(ValueError):
                classify_csv(source, output, "text", lambda _: "unknown", run_id="first")
            self.assertFalse(output.exists())
            with self.assertRaises(ValueError):
                classify_csv(source, output, "text", lambda _: "neutral", run_id="different")
            pd.DataFrame({"text": ["changed"]}).to_csv(source, index=False)
            with self.assertRaises(ValueError):
                classify_csv(source, output, "text", lambda _: "neutral", run_id="first")

    def test_openai_adapter_uses_injected_client_without_network(self):
        captured = {}

        def create(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="negativ"))])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        predictor = make_openai_predictor(client, "supplied-model")
        self.assertEqual(predictor("example"), -1)
        self.assertEqual(captured["model"], "supplied-model")
        self.assertEqual(captured["messages"][0]["content"], SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
