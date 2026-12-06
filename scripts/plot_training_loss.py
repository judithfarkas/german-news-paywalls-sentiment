"""Reconstruct one historical BERT training curve from preserved notebook output.

Default: plot the included CSV. --notebook additionally re-extracts the archived
five-epoch log and its provenance, without executing any notebook or model.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "bert_headline_training"
LOSS_COLUMN = "mean_minibatch_training_cross_entropy"


def _stream_text(cell):
    parts = []
    for output in cell.get("outputs", []):
        if output.get("output_type") == "error":
            raise ValueError("The source cell contains an execution error.")
        if output.get("output_type") == "stream":
            value = output.get("text", "")
            parts.append("".join(value) if isinstance(value, list) else value)
    return "".join(parts)


def extract(notebook_path):
    """Extract the specific archived run, preserving decimal values verbatim."""
    raw = Path(notebook_path).read_bytes()
    notebook = json.loads(raw)
    cell = notebook["cells"][15]
    definition = notebook["cells"][13]
    if cell.get("cell_type") != "code" or cell.get("execution_count") is None:
        raise ValueError("Expected an executed final-fit cell at zero-based index 15.")
    code = "".join(definition.get("source", []))
    if "avg_loss = total_loss / len(train_dataloader)" not in code:
        raise ValueError("The historical loss definition is not the expected mean over batches.")
    output = _stream_text(cell)
    matches = re.findall(r"^Epoch (\d+)/(\d+), Loss: ([0-9.eE+-]+)\s*$", output, re.MULTILINE)
    if len(matches) != 5 or [int(m[0]) for m in matches] != list(range(1, 6)):
        raise ValueError("Expected the complete five-epoch historical series.")
    if any(int(total) != 5 or not math.isfinite(float(loss)) or float(loss) < 0
           for _, total, loss in matches):
        raise ValueError("Invalid historical epoch/loss record.")
    log = "\n".join("Epoch {}/{}, Loss: {}".format(*m) for m in matches) + "\n"
    accuracy = re.search(r"^Test Accuracy: ([0-9.]+)%\s*$", output, re.MULTILINE)
    if accuracy:
        log += accuracy.group(0).strip() + "\n"
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "training_loss.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", LOSS_COLUMN])
        writer.writerows((epoch, loss) for epoch, _, loss in matches)
    (DATA / "training_log.txt").write_text(log, encoding="utf-8")
    provenance = {
        "source_notebook": Path(notebook_path).name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_cell_index_zero_based": 15,
        "source_execution_count": cell["execution_count"],
        "loss_definition_cell_index_zero_based": 13,
        "source_cell_sha256": hashlib.sha256(json.dumps(cell, sort_keys=True).encode()).hexdigest(),
        "log_sha256": hashlib.sha256(log.encode()).hexdigest(),
        "figure_status": "New rendering reconstructed from original saved numerical output; not an original saved figure or a new training run.",
        "metric_definition": "Unweighted arithmetic mean of minibatch mean CrossEntropyLoss values for each epoch; the final batch can be smaller.",
        "model": "bert-base-german-cased, three sentiment classes",
        "optimizer_and_schedule": "AdamW with OneCycleLR, as defined in source cell 13.",
        "exact_selected_hyperparameters": None,
        "hyperparameter_caveat": "The fit references best_params. The grid-search cell has no execution count and the selected parameter values are not retained in this notebook.",
        "validation_history_available": False,
        "validation_caveat": "The final fit omits validation arguments. No per-epoch validation/test trajectory is available for this run.",
        "final_reported_test_accuracy_percent": float(accuracy.group(1)) if accuracy else None,
        "interpretation": "A single optimization trace. Decreasing training loss does not establish generalization, optimal stopping, or uncertainty across seeds.",
        "relation_to_refactored_trainer": "This historical five-epoch scheduled run is separate from the refactored three-epoch baseline; its scores are not claimed to be reproduced by the baseline.",
    }
    (DATA / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def plot():
    """Use a restrained journal-style layout with observed points and no smoothing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    with (DATA / "training_loss.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    epochs = [int(row["epoch"]) for row in rows]
    losses = [float(row[LOSS_COLUMN]) for row in rows]
    style = {"font.family": "serif", "font.size": 10, "axes.labelsize": 10,
             "axes.linewidth": .7, "xtick.labelsize": 9, "ytick.labelsize": 9,
             "svg.fonttype": "none", "svg.hashsalt": "news-thesis",
             "figure.facecolor": "white", "axes.facecolor": "white"}
    with plt.rc_context(style):
        figure, axis = plt.subplots(figsize=(4.2, 2.9), layout="constrained")
        axis.plot(epochs, losses, color="black", linewidth=1.1, marker="o",
                  markersize=4.2, markerfacecolor="white", markeredgewidth=.9)
        axis.set(xlabel="Epoch", ylabel="Mean mini-batch cross-entropy", xlim=(.8, 5.2), ylim=(0, .9))
        axis.set_xticks(epochs)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(direction="out", width=.7)
        destination = ROOT / "figures"
        destination.mkdir(exist_ok=True)
        figure.savefig(destination / "bert_headline_training_loss.png", dpi=400)
        figure.savefig(destination / "bert_headline_training_loss.svg", metadata={"Date": None})
        plt.close(figure)
    print(destination / "bert_headline_training_loss.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, help="Optional original historical notebook to re-extract")
    args = parser.parse_args()
    if args.notebook:
        extract(args.notebook)
    plot()


if __name__ == "__main__":
    main()
