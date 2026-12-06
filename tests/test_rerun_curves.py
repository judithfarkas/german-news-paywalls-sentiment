"""Scientific safeguards for figures: complete runs and comparable loss measures."""

import copy
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/plot_rerun_curves.py"
SPEC = importlib.util.spec_from_file_location("plot_rerun_curves", SCRIPT)
PLOTS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PLOTS)


def example(column="Headline", initial=False):
    """Synthetic data used only in temporary test directories, never published."""
    return {
        "status": "complete", "text_column": column,
        "config": {"model_name": "test-only-model", "epochs": 2, "seed": 42,
                   "batch_size": 8, "learning_rate": .00004, "max_length": 512},
        "splits": {"train": {"n": 9, "class_support": [3, 3, 3]},
                   "validation": {"n": 6, "class_support": [2, 2, 2]},
                   "test": {"n": 3, "class_support": [1, 1, 1]}},
        "history": [{"epoch": epoch, "training_loss": .99,
                     "train_evaluation": {"loss": .8 / (epoch + 1), "n": 9},
                     "validation": {"loss": 1.0 / (epoch + 1), "macro_f1": .25 * epoch, "n": 6}}
                    for epoch in range(0 if initial else 1, 3)],
        "test": {"n": 3, "macro_f1": .5},
    }


class RerunCurveTests(unittest.TestCase):
    def test_plotted_training_loss_is_same_checkpoint_evaluation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "experiment.json"
            data = example()
            path.write_text(json.dumps(data))
            result = PLOTS.load_run(path, "Headline")
            self.assertEqual(result["train_loss"], [.4, .8 / 3])
            self.assertNotIn(.99, result["train_loss"])
            del data["history"][0]["train_evaluation"]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                PLOTS.load_run(path, "Headline")

    def test_initial_baseline_is_supported_without_inventing_missing_epochs(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "experiment.json"
            data = example(initial=True)
            path.write_text(json.dumps(data))
            self.assertEqual(PLOTS.load_run(path, "Headline")["epochs"], [0, 1, 2])
            for invalid in [[data["history"][0], data["history"][2]],
                            [data["history"][1], data["history"][1]], data["history"][:2]]:
                bad = copy.deepcopy(data)
                bad["history"] = invalid
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    PLOTS.load_run(path, "Headline")

    def test_partial_runs_invalid_metrics_and_miscounted_support_are_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "experiment.json"
            bad_runs = []
            for status in ["running", "failed"]:
                bad = example(); bad["status"] = status; bad_runs.append(bad)
            bad = example(); del bad["test"]; bad_runs.append(bad)
            bad = example(); bad["splits"]["validation"]["class_support"] = [1, 1, 1]; bad_runs.append(bad)
            for field, value in [("loss", float("nan")), ("loss", -.1), ("macro_f1", 1.1), ("macro_f1", True)]:
                bad = example(); bad["history"][0]["validation"][field] = value; bad_runs.append(bad)
            for bad in bad_runs:
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    PLOTS.load_run(path, "Headline")

    def test_paired_figures_require_matching_recorded_protocol(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for task, column in [("headline", "Headline"), ("abstract", "Abstract")]:
                (root / task).mkdir()
                (root / task / "experiment.json").write_text(json.dumps(example(column)))
            self.assertEqual(set(PLOTS.load_runs(root)), {"headline", "abstract"})
            abstract = example("Abstract")
            abstract["config"]["learning_rate"] = .0001
            (root / "abstract/experiment.json").write_text(json.dumps(abstract))
            with self.assertRaises(ValueError):
                PLOTS.load_runs(root)


if __name__ == "__main__":
    unittest.main()
