"""Plot measured, same-checkpoint learning curves from completed BERT reruns.

Inputs are the text-free headline/experiment.json and abstract/experiment.json
written by the trainer. Online training loss is not used: training and
validation losses must both be evaluated at the same saved epoch checkpoint.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = (("headline", "Headline", "Headlines"), ("abstract", "Abstract", "Abstracts"))


def _number(value, name, *, upper=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + " must be numeric.")
    if not math.isfinite(value) or value < 0 or (upper is not None and value > upper):
        raise ValueError(name + " is outside its valid range.")
    return float(value)


def load_run(path, expected_text_column):
    """Reject partial runs or incomplete checkpoints instead of filling gaps."""
    path = Path(path)
    raw = path.read_bytes()
    record = json.loads(raw)
    if record.get("status", "complete") not in {"complete", "completed"}:
        raise ValueError("Only completed experiments can be plotted: " + str(path))
    config = record.get("config", {})
    epochs = config.get("epochs")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("config.epochs must be a positive integer.")
    if not isinstance(config.get("model_name"), str) or not config["model_name"].strip():
        raise ValueError("A recorded model identifier is required.")
    seed = config.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("A recorded nonnegative integer seed is required.")
    if record.get("text_column") != expected_text_column:
        raise ValueError("Unexpected task/text column in " + str(path))
    for split in ["train", "validation", "test"]:
        metadata = record.get("splits", {}).get(split, {})
        n = metadata.get("n")
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("A positive sample size is required for split " + split)
        support = metadata.get("class_support")
        if not isinstance(support, list) or len(support) != 3:
            raise ValueError("Three-class support is required for split " + split)
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in support) or sum(support) != n:
            raise ValueError("Class support does not reconcile for split " + split)
    final_test = record.get("test")
    if not isinstance(final_test, dict) or final_test.get("n") != record["splits"]["test"]["n"]:
        raise ValueError("The final test evaluation is missing or incomplete.")
    history = record.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("The experiment contains no epoch history.")
    epoch_values = [row.get("epoch") for row in history]
    if any(isinstance(x, bool) or not isinstance(x, int) for x in epoch_values):
        raise ValueError("Epoch indices must be integers.")
    if epoch_values not in [list(range(1, epochs + 1)), list(range(0, epochs + 1))]:
        raise ValueError("The history must contain every epoch exactly once, optionally including epoch 0.")
    train_loss, validation_loss, validation_f1 = [], [], []
    for row in history:
        train = row.get("train_evaluation", {})
        validation = row.get("validation", {})
        if train.get("n") != record["splits"]["train"]["n"]:
            raise ValueError("Checkpoint training evaluation has the wrong sample size.")
        if validation.get("n") != record["splits"]["validation"]["n"]:
            raise ValueError("Checkpoint validation evaluation has the wrong sample size.")
        train_loss.append(_number(train.get("loss"), "train_evaluation.loss"))
        validation_loss.append(_number(validation.get("loss"), "validation.loss"))
        validation_f1.append(_number(validation.get("macro_f1"), "validation.macro_f1", upper=1))
    return {"config": config, "epochs": epoch_values, "train_loss": train_loss,
            "validation_loss": validation_loss, "validation_f1": validation_f1,
            "splits": record["splits"], "source_sha256": hashlib.sha256(raw).hexdigest()}


def load_runs(experiments):
    """Load the two predeclared tasks and check their plotted protocol matches."""
    experiments = Path(experiments)
    runs = {folder: load_run(experiments / folder / "experiment.json", column)
            for folder, column, _ in TASKS}
    headline, abstract = runs["headline"], runs["abstract"]
    for key in ["model_name", "revision", "epochs", "seed", "batch_size", "learning_rate", "max_length", "dynamic_padding"]:
        if headline["config"].get(key) != abstract["config"].get(key):
            raise ValueError("Task configurations differ for " + key + "; use separate protocol figures.")
    if headline["epochs"] != abstract["epochs"]:
        raise ValueError("Task checkpoint epochs differ.")
    return runs


def plot_curves(experiments, output):
    runs = load_runs(experiments)
    curve_rows, test_rows = [], []
    for folder, _, _ in TASKS:
        run = runs[folder]
        for epoch, training, validation, f1 in zip(run["epochs"], run["train_loss"], run["validation_loss"], run["validation_f1"]):
            curve_rows.append({"task": folder, "epoch": epoch, "training_eval_loss": training,
                "validation_loss": validation, "validation_macro_f1": f1})
        source = json.loads((Path(experiments) / folder / "experiment.json").read_text())
        test = source["test"]
        test_rows.append({"task": folder, "train_n": run["splits"]["train"]["n"],
            "validation_n": run["splits"]["validation"]["n"], "test_n": test["n"],
            "test_accuracy": test["accuracy"], "test_macro_f1": test["macro_f1"],
            "test_negative_recall": test["class_recall"][0], "test_neutral_recall": test["class_recall"][1],
            "test_positive_recall": test["class_recall"][2]})
    for filename, rows in [("learning_curves.csv", curve_rows), ("test_metrics.csv", test_rows)]:
        with (Path(experiments) / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "serif", "font.size": 9, "axes.labelsize": 9,
             "axes.titlesize": 9, "axes.linewidth": .65,
             "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
             "svg.fonttype": "none", "svg.hashsalt": "news-thesis",
             "figure.facecolor": "white", "axes.facecolor": "white"}
    description = "Measured BERT rerun checkpoints. Source SHA-256: " + "; ".join(
        folder + "=" + runs[folder]["source_sha256"] for folder, _, _ in TASKS)
    maximum_loss = max(value for run in runs.values()
                       for series in [run["train_loss"], run["validation_loss"]] for value in series)
    with plt.rc_context(style):
        for measure, stem, ylabel in [
            ("loss", "bert_rerun_loss", "Cross-entropy loss"),
            ("f1", "bert_rerun_validation_f1", "Validation macro-F1"),
        ]:
            figure, axes = plt.subplots(1, 2, figsize=(6.5, 2.65), sharey=True, layout="constrained")
            for index, (axis, (folder, _, title)) in enumerate(zip(axes, TASKS)):
                run = runs[folder]
                axis.set_title("({}) {}".format("ab"[index], title), loc="left", pad=7)
                if measure == "loss":
                    axis.plot(run["epochs"], run["train_loss"], color="black", linestyle="-",
                              marker="o", markersize=3.5, markerfacecolor="white",
                              markeredgewidth=.8, linewidth=1, label="Training")
                    axis.plot(run["epochs"], run["validation_loss"], color="black", linestyle="--",
                              marker="s", markersize=3.2, markerfacecolor="white",
                              markeredgewidth=.8, linewidth=1, label="Validation")
                    axis.set_ylim(0, maximum_loss * 1.08 if maximum_loss else 1)
                    axis.legend(frameon=False, loc="best", handlelength=2.2)
                    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
                else:
                    axis.plot(run["epochs"], run["validation_f1"], color="black", linestyle="-",
                              marker="o", markersize=3.5, markerfacecolor="white",
                              markeredgewidth=.8, linewidth=1)
                    axis.set_ylim(0, 1)
                    axis.set_yticks([0, .2, .4, .6, .8, 1])
                axis.set_xlabel("Epoch")
                axis.set_xticks(run["epochs"])
                first, last = run["epochs"][0], run["epochs"][-1]
                axis.set_xlim(first - .15, last + .15)
                axis.spines["top"].set_visible(False)
                axis.spines["right"].set_visible(False)
                axis.tick_params(direction="out", width=.65, length=3)
            axes[0].set_ylabel(ylabel)
            figure.savefig(output / (stem + ".png"), dpi=400, metadata={"Description": description})
            figure.savefig(output / (stem + ".svg"), metadata={"Description": description, "Date": None})
            plt.close(figure)
    return [output / (stem + ".png") for stem in ["bert_rerun_loss", "bert_rerun_validation_f1"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=ROOT / "experiments/rerun_2026")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    for path in plot_curves(args.experiments, args.output):
        print(path)


if __name__ == "__main__":
    main()
