"""Plot the README figures from the public, text-free data.

paywall_share          monthly Plus share per outlet, cleaned rows of
                       data/release/corpus_links.csv.gz (SZ has none)
sentiment_by_access    negative headlines and abstracts, free vs Plus,
                       data/aggregated/outlet_summary.csv
classifier_validation  macro-F1 per approach, recomputed from the count matrices
                       in data/aggregated/model_validation.json
"""

import argparse
import hashlib
import math
from pathlib import Path

import pandas as pd

from news_thesis.evaluation import evaluate_counts

ROOT = Path(__file__).resolve().parents[1]
ACCENT, LIGHT, CONTEXT = "#1757ac", "#84b9f3", "#8c8c8c"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TASKS = (("headline", "Headline", "Headlines"), ("abstract", "Abstract", "Abstracts"))
CHOSEN = "GPT-3.5 (fine-tuned)"
DISPLAY_NAMES = {"German BERT": "German BERT (fine-tuned)",
                 "Majority baseline (neutral)": "Majority class"}
STYLE = {"font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
         "text.color": INK, "axes.titlecolor": INK, "axes.labelcolor": MUTED,
         "axes.edgecolor": AXIS, "axes.linewidth": .8, "axes.spines.top": False,
         "axes.spines.right": False, "xtick.color": AXIS, "ytick.color": AXIS,
         "xtick.labelcolor": MUTED, "ytick.labelcolor": INK, "grid.color": GRID,
         "grid.linewidth": .6, "svg.fonttype": "none", "svg.hashsalt": "news-thesis",
         "figure.facecolor": "white", "axes.facecolor": "white"}
DOT = {"marker": "o", "linestyle": "none", "markersize": 7, "markeredgecolor": "white",
       "markeredgewidth": 1.2}


def plus_share(corpus):
    """Monthly percentage of Plus articles per outlet in the cleaned datasets."""
    cleaned = corpus[corpus["Stage"] == "cleaned"]
    month = pd.to_datetime(cleaned["DateTime"]).dt.to_period("M").rename("Month")
    share = cleaned.groupby(["News Website", month])["Plus"].mean().mul(100).unstack(0)
    expected = pd.period_range(share.index.min(), share.index.max(), freq="M")
    if not share.index.equals(expected) or share.isna().any().any():
        raise ValueError("Every outlet needs articles in every month.")
    return share


def negative_share(summary):
    """Percentage of headlines and abstracts labelled negative, by outlet and Plus."""
    rows = summary.set_index(["outlet", "plus"])
    shares = {}
    for key, _, _ in TASKS:
        labels = rows[[key + "_negative", key + "_neutral", key + "_positive"]]
        if (labels.sum(axis=1) != rows["n"]).any():
            raise ValueError("Every article needs exactly one " + key + " label.")
        shares[key] = rows[key + "_negative"] / rows["n"] * 100
    return shares


def macro_f1(path):
    """Macro-F1 per (task, model), recomputed from the archived count matrices."""
    return {(run["task"], run["model"]): run["macro_f1"] for run in evaluate_counts(path)}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rows(axis, labels):
    axis.set_ylim(len(labels) - .5, -.5)
    axis.set_yticks(range(len(labels)), labels)
    axis.tick_params(axis="y", length=0)
    axis.spines["left"].set_visible(False)
    axis.grid(axis="x")
    axis.set_axisbelow(True)


def _save(figure, output, stem, description):
    paths = []
    for suffix, options in [(".png", {"dpi": 300}), (".svg", {})]:
        metadata = {"Description": description}
        if suffix == ".svg":
            metadata["Date"] = None
        figure.savefig(output / (stem + suffix), metadata=metadata, **options)
        paths.append(output / (stem + suffix))
    return paths


def plot_paywall_share(plt, share, output, description):
    from matplotlib.dates import DateFormatter, MonthLocator, YearLocator

    outlets = share.loc[share.index.year == share.index.year.max()].mean()
    outlets = outlets.sort_values(ascending=False).index
    months = share.index.to_timestamp()
    figure, axes = plt.subplots(1, len(outlets), figsize=(7, 2.3), sharey=True,
                                layout="constrained")
    for axis, outlet in zip(axes, outlets):
        values = share[outlet]
        axis.fill_between(months, values, color=ACCENT, alpha=.08, linewidth=0)
        axis.plot(months, values, color=ACCENT, linewidth=1.3)
        for index, align, neighbours in [(0, "left", values.iloc[1:4]),
                                         (-1, "right", values.iloc[-4:-1])]:
            value = values.iloc[index]
            below = neighbours.mean() > value
            axis.plot(months[index], value, color=ACCENT, clip_on=False, zorder=3,
                      **{**DOT, "markersize": 5})
            axis.annotate("{:.1f}%".format(value), (months[index], value),
                          xytext=(0, -7 if below else 6), textcoords="offset points",
                          ha=align, va="top" if below else "bottom", fontsize=8)
        axis.set_title(outlet, loc="left")
        axis.set_xlim(months[0], months[-1])
        top = 10 * math.ceil(share.max().max() / 10)
        axis.set_ylim(0, top)
        axis.set_yticks(range(0, top + 1, 10))
        axis.xaxis.set_major_locator(YearLocator())
        axis.xaxis.set_major_formatter(DateFormatter(""))
        axis.xaxis.set_minor_locator(MonthLocator(bymonth=7))
        axis.xaxis.set_minor_formatter(DateFormatter("%Y"))
        axis.tick_params(axis="x", which="minor", length=0)
        axis.tick_params(axis="y", length=0)
        axis.spines["left"].set_visible(False)
        axis.grid(axis="y")
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Plus articles (%)")
    return _save(figure, output, "paywall_share", description)


def plot_sentiment_by_access(plt, shares, output, description):
    gap = shares["headline"].xs(1, level="plus") - shares["headline"].xs(0, level="plus")
    outlets = list(gap.sort_values(ascending=False).index)
    figure, axes = plt.subplots(1, 2, figsize=(7, 2.3), sharey=True, layout="constrained")
    for index, (axis, (key, _, title)) in enumerate(zip(axes, TASKS)):
        for row, outlet in enumerate(outlets):
            free, plus = shares[key][(outlet, 0)], shares[key][(outlet, 1)]
            axis.plot([free, plus], [row, row], color=AXIS, linewidth=2,
                      solid_capstyle="butt", zorder=1)
            axis.plot(free, row, color=LIGHT, zorder=2, label="Free", **DOT)
            axis.plot(plus, row, color=ACCENT, zorder=3, label="Plus", **DOT)
            axis.annotate("+{:.1f} pp".format(plus - free), (plus, row), xytext=(7, 0),
                          textcoords="offset points", va="center", fontsize=8, color=MUTED)
        axis.set_title("({}) {}".format("ab"[index], title), loc="left")
        axis.set_xlim(0, 70)
        axis.set_xticks(range(0, 71, 10))
        axis.set_xlabel("Labelled negative (%)")
        _rows(axis, outlets)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles[:2], labels[:2], loc="outside upper right", ncols=2,
                  frameon=False, handletextpad=.3, columnspacing=1.2)
    return _save(figure, output, "sentiment_by_access", description)


def plot_classifier_validation(plt, scores, output, description):
    models = sorted({model for _, model in scores},
                    key=lambda model: -sum(scores[(task, model)] for _, task, _ in TASKS))
    names = [DISPLAY_NAMES.get(model, model) for model in models]
    figure, axes = plt.subplots(1, 2, figsize=(7, 2.3), sharey=True, layout="constrained")
    for index, (axis, (_, task, title)) in enumerate(zip(axes, TASKS)):
        for row, model in enumerate(models):
            value = scores[(task, model)]
            axis.plot(value, row, color=ACCENT if model == CHOSEN else CONTEXT, zorder=3, **DOT)
            axis.annotate("{:.2f}".format(value), (value, row), xytext=(7, 0),
                          textcoords="offset points", va="center", fontsize=8)
        axis.set_title("({}) {}".format("ab"[index], title), loc="left")
        axis.set_xlim(0, 1)
        axis.set_xticks([0, .2, .4, .6, .8, 1])
        axis.set_xlabel("Macro-F1, human-coded test set")
        _rows(axis, names)
    for label in axes[0].get_yticklabels():
        if label.get_text() != DISPLAY_NAMES.get(CHOSEN, CHOSEN):
            label.set_color(MUTED)
    return _save(figure, output, "classifier_validation", description)


def plot_findings(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, output = Path(data), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    corpus = data / "release/corpus_links.csv.gz"
    summary = data / "aggregated/outlet_summary.csv"
    validation = data / "aggregated/model_validation.json"
    paths = []
    with plt.rc_context(STYLE):
        for function, values, source in [
            (plot_paywall_share, plus_share(pd.read_csv(corpus)), corpus),
            (plot_sentiment_by_access, negative_share(pd.read_csv(summary)), summary),
            (plot_classifier_validation, macro_f1(validation), validation),
        ]:
            description = "Source: {} (SHA-256 {})".format(source.name, _sha256(source))
            paths += function(plt, values, output, description)
            plt.close("all")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    for path in plot_findings(args.data, args.output):
        print(path)


if __name__ == "__main__":
    main()
