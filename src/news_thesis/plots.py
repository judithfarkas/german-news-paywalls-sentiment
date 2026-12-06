"""Publication figures built entirely from the small public aggregate tables."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from .evaluation import classification_metrics
from .dataset import OUTLETS

INK = "#182D43"
TEAL = "#007F86"
SLATE = "#8192A8"
BLUE = "#3267B0"
PAPER = "#FBFCFE"
GRID = "#E5EAF0"
SOURCE_NOTE = "Constructed sentiment sample, 2019-2022. Plus is the publisher marker; Standard may include metered access."


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": False,
        "axes.facecolor": PAPER, "figure.facecolor": PAPER,
        "axes.axisbelow": True, "grid.color": GRID,
        "svg.fonttype": "none", "savefig.facecolor": PAPER,
    })


def _canvas(title, subtitle, note=SOURCE_NOTE, panels=1, height=6.5):
    fig, axes = plt.subplots(1, panels, figsize=(12, height), squeeze=False)
    fig.subplots_adjust(left=.14, right=.94, bottom=.19, top=.73, wspace=.30)
    fig.text(.065, .925, title, fontsize=22, weight="bold", ha="left")
    fig.text(.065, .86, subtitle, fontsize=11.5, color="#4A6075", ha="left")
    fig.text(.065, .045, note, fontsize=9, color="#53677C", ha="left", linespacing=1.5)
    return fig, axes[0]


def _save(fig, output, stem):
    fig.savefig(output / (stem + ".png"), dpi=180)
    fig.savefig(output / (stem + ".svg"))
    plt.close(fig)


def _tier_legend(fig):
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=c,
                      markeredgecolor=c, markersize=8, label=l)
               for c, l in [(SLATE, "Standard (Plus=0)"), (TEAL, "Plus (Plus=1)")]]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.058, .825),
               ncol=2, frameon=False, fontsize=10)


def _rate(frame, task, negative_only=False):
    prefix = task.lower()
    numerator = frame[prefix + "_negative"].copy()
    if not negative_only:
        numerator = numerator + frame[prefix + "_positive"]
    return numerator / frame["n"]


def _coverage(summary, output):
    counts = summary.pivot(index="outlet", columns="plus", values="n").reindex(OUTLETS)
    fig, (ax,) = _canvas("The analysis sample spans four news outlets",
        "{:,} articles with historical headline and abstract sentiment labels".format(int(summary.n.sum())))
    y = np.arange(len(OUTLETS))
    ax.barh(y, counts[0], color=SLATE, height=.48)
    ax.barh(y, counts[1], left=counts[0], color=TEAL, height=.48)
    for i, (_, row) in enumerate(counts.iterrows()):
        total = int(row.sum())
        ax.text(total + 600, i, "{:,}  |  {:.1%} Plus".format(total, row[1] / total),
                va="center", fontsize=10.5)
    ax.set(yticks=y, yticklabels=OUTLETS, xlabel="Articles in the constructed sample", xlim=(0, 54000))
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "{:.0f}k".format(v / 1000)))
    ax.grid(axis="x")
    _tier_legend(fig)
    _save(fig, output, "01_sample_coverage")


def _depth(summary, pooled, output):
    medians = pooled.set_index("plus").median_words
    fig, (ax,) = _canvas("Plus articles are longer in every outlet",
        "Median article length in words; medians limit the influence of extraction outliers",
        SOURCE_NOTE + "\nPooled medians: Standard {:g} words; Plus {:g} words. Length is not a measure of quality or reader value.".format(medians[0], medians[1]))
    y = np.arange(len(OUTLETS))
    for i, outlet in enumerate(OUTLETS):
        rows = summary.loc[summary.outlet.eq(outlet)].set_index("plus")
        a, b = rows.loc[0, "median_words"], rows.loc[1, "median_words"]
        ax.plot([a, b], [i, i], color="#CAD3DE", lw=4, solid_capstyle="round")
        ax.scatter([a, b], [i, i], c=[SLATE, TEAL], s=110, zorder=3)
        label_a = "{:,.0f}".format(a) if float(a).is_integer() else "{:,.1f}".format(a)
        label_b = "{:,.0f}".format(b) if float(b).is_integer() else "{:,.1f}".format(b)
        ax.text(a - 27, i, label_a, ha="right", va="center", color="#53677C")
        ax.text(b + 27, i, label_b, ha="left", va="center", color=TEAL, weight="bold")
    ax.set(yticks=y, yticklabels=OUTLETS, xlabel="Median body words", xlim=(0, 1250), ylim=(-.6, 3.6))
    ax.invert_yaxis()
    ax.grid(axis="x")
    _tier_legend(fig)
    _save(fig, output, "02_article_depth")


def _sentiment(summary, output):
    fig, axes = _canvas("Non-neutral labels are more common in Plus content",
        "Share labeled negative or positive; these are machine measurements, not emotional intensity",
        SOURCE_NOTE + "\nDifferences describe associations in this sample. They do not identify a causal effect of paywalls.", panels=2)
    fig.subplots_adjust(left=.14, right=.92, wspace=.38)
    for ax, task in zip(axes, ["Headline", "Abstract"]):
        for i, outlet in enumerate(OUTLETS):
            rows = summary.loc[summary.outlet.eq(outlet)].set_index("plus")
            rates = _rate(rows, task)
            a, b = rates[0] * 100, rates[1] * 100
            ax.plot([a, b], [i, i], color="#CAD3DE", lw=3)
            ax.scatter([a, b], [i, i], c=[SLATE, TEAL], s=70, zorder=3)
        ax.set(yticks=range(4), yticklabels=OUTLETS, xlim=(0, 70), ylim=(-.6, 3.6), xlabel="Non-neutral share (%)")
        ax.invert_yaxis()
        ax.set_title(task, loc="left", fontsize=13, weight="bold", pad=16)
        ax.grid(axis="x")
    _tier_legend(fig)
    _save(fig, output, "03_non_neutral_gap")


def _agency(summary, nonagency, output):
    outlets = [o for o in OUTLETS if o in set(nonagency.outlet)]
    fig, (ax,) = _canvas("Agency content changes the size of the gap",
        "Plus minus Standard in non-neutral headline share, in percentage points",
        "Within-outlet descriptive sensitivity check. Bild is excluded because all agency labels are missing.\nKnown nonagency means News Agency=0; missing labels are never treated as zero.")
    for i, outlet in enumerate(outlets):
        full = _rate(summary.loc[summary.outlet.eq(outlet)].set_index("plus"), "Headline")
        restricted = _rate(nonagency.loc[nonagency.outlet.eq(outlet)].set_index("plus"), "Headline")
        a, b = 100 * (full[1] - full[0]), 100 * (restricted[1] - restricted[0])
        ax.plot([a, b], [i, i], color="#CAD3DE", lw=4)
        ax.scatter([a, b], [i, i], c=[SLATE, BLUE], s=105, zorder=3)
        ax.text(a + .6, i, "{:.1f} pp".format(a), va="center", ha="left", color="#53677C")
        ax.text(b - .6, i, "{:.1f} pp".format(b), va="center", ha="right", color=BLUE, weight="bold")
    ax.set(yticks=range(len(outlets)), yticklabels=outlets, xlabel="Plus minus Standard (percentage points)",
           xlim=(0, 33), ylim=(-.6, len(outlets) - .4))
    ax.invert_yaxis()
    ax.grid(axis="x")
    fig.legend(handles=[Line2D([0], [0], marker="o", color=c, linestyle="", label=l)
                       for c, l in [(SLATE, "All sampled articles"), (BLUE, "Known nonagency articles only")]],
               loc="upper left", bbox_to_anchor=(.058, .825), ncol=2, frameon=False, fontsize=10)
    _save(fig, output, "04_agency_sensitivity")


def _model_comparison(validation, output):
    order = ["Majority baseline (neutral)", "GerVADER (lexicon)", "German BERT",
             "GPT-3.5 (prompted)", "GPT-3.5 (fine-tuned)"]
    labels = ["Always neutral", "GerVADER", "German BERT", "GPT-3.5 prompted", "GPT-3.5 fine-tuned"]
    rows = []
    for run in validation["runs"]:
        result = classification_metrics(run["confusion"])
        rows.append({"task": run["task"], "model": run["model"], **{k: result[k] for k in
                     ["n", "accuracy", "macro_precision", "macro_recall", "macro_f1"]}})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "model_metrics.csv", index=False)
    fig, axes = _canvas("Accuracy alone hides minority-class errors",
        "Historical model comparison on the same 447 human-labeled texts per task",
        "Metrics recomputed from archived prediction counts. Configurations reused these test sets; this is an exploratory historical comparison.\nSelected configurations are documented in data/README.md. No models or APIs are called to reproduce these figures.",
        panels=2, height=7)
    fig.subplots_adjust(left=.22, right=.94, wspace=.55, top=.72)
    for ax, task in zip(axes, ["Headline", "Abstract"]):
        task_rows = metrics.loc[metrics.task.eq(task)].set_index("model").reindex(order)
        y = np.arange(5)
        ax.scatter(task_rows.accuracy, y - .11, color=SLATE, s=55, label="Accuracy", zorder=3)
        ax.scatter(task_rows.macro_f1, y + .11, color=TEAL, s=70, label="Macro-F1", zorder=3)
        for i, value in enumerate(task_rows.macro_f1):
            ax.text(value + .025, i + .11, "{:.3f}".format(value), va="center", fontsize=9, color=TEAL)
        ax.set(yticks=y, yticklabels=labels, xlim=(0, 1.0), ylim=(-.5, 4.5), xlabel="Score (0-1)")
        ax.invert_yaxis()
        ax.grid(axis="x")
        ax.set_title(task, loc="left", fontsize=13, weight="bold", pad=14)
    fig.legend(handles=[Line2D([0], [0], marker="o", linestyle="", color=c, label=l)
                       for c, l in [(SLATE, "Accuracy"), (TEAL, "Macro-F1")]],
               loc="upper left", bbox_to_anchor=(.058, .825), ncol=2, frameon=False, fontsize=10)
    _save(fig, output, "05_model_validation")


def _confusion(validation, output):
    fig, axes = _canvas("Positive sentiment remains difficult to detect",
        "Fine-tuned GPT-3.5: count and percentage within each human-labeled class",
        "Rows: human reference. Columns: model prediction. Color: recall-normalized proportion (0-100%).\nOnly 13 positive headlines and 23 positive abstracts were available; overall accuracy is an incomplete summary.", panels=2, height=7.2)
    fig.subplots_adjust(left=.14, right=.91, top=.73, bottom=.23, wspace=.45)
    labels = validation["label_order"]
    for ax, task in zip(axes, ["Headline", "Abstract"]):
        run = next(r for r in validation["runs"] if r["task"] == task and r["model"] == "GPT-3.5 (fine-tuned)")
        matrix = np.array(run["confusion"])
        norm = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(norm, vmin=0, vmax=1, cmap="Blues", aspect="equal")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, "{}\n{:.1%}".format(matrix[i, j], norm[i, j]), ha="center", va="center",
                        color="white" if norm[i, j] > .55 else INK, fontsize=12, linespacing=1.5)
        ax.set(xticks=range(3), xticklabels=labels, yticks=range(3),
               yticklabels=["{} (n={})".format(l, n) for l, n in zip(labels, matrix.sum(axis=1))],
               xlabel="Predicted sentiment")
        ax.tick_params(length=0)
        ax.set_title(task, loc="left", fontsize=13, weight="bold", pad=15)
    _save(fig, output, "06_confusion_matrices")


def build_figures(data, output):
    data, output = Path(data), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(data / "outlet_summary.csv")
    pooled = pd.read_csv(data / "pooled_summary.csv")
    nonagency = pd.read_csv(data / "nonagency_summary.csv")
    validation = json.loads((data / "model_validation.json").read_text(encoding="utf-8"))
    _style()
    _coverage(summary, output)
    _depth(summary, pooled, output)
    _sentiment(summary, output)
    _agency(summary, nonagency, output)
    _model_comparison(validation, output)
    _confusion(validation, output)
