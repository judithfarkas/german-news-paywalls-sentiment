# What's behind the wall?

A content and sentiment analysis of soft paywall versus freely available articles in four major German media sources: Bild, Der Spiegel, Süddeutsche Zeitung (SZ) and Die Welt, 2019–2022.

Master's thesis by Anna Dustdar and Judith Farkas, Department of Media Economics, University of Cologne, February 2024.

**[Thesis (PDF)](thesis/master-thesis.pdf)** · **[Data](data/README.md)** · **[Citation](#citation)**

![Monthly share of Plus articles for Welt, Spiegel and Bild, 2019–2022](figures/paywall_share.png)

*Share of articles behind the paywall (Plus) per month. SZ is omitted: its cleaned article list was not preserved.*

![Share of negative headlines and abstracts, free vs Plus, per outlet](figures/sentiment_by_access.png)

*Headlines and abstracts labelled negative by fine-tuned GPT-3.5 in the 102,161-article sentiment sample (thesis Table 5).*

![Macro-F1 of the sentiment classifiers on the human-coded test set](figures/classifier_validation.png)

*Macro-F1 on 447 human-coded texts per task (thesis Table 3). The same texts were used to choose among configurations, so the scores are optimistic.*

## Repository

| | |
|---|---|
| [`thesis/`](thesis/master-thesis.pdf) | Thesis PDF |
| [`data/`](data/README.md) | Article links, metadata and sentiment labels (no article text); aggregate tables |
| [`src/news_thesis/`](src/news_thesis) | Package and `news-thesis` command: collection, cleaning, analysis, regression, classification, evaluation |
| [`scripts/`](scripts) | Figures and the BERT rerun |
| [`experiments/`](experiments) | BERT training log; protocol and results of the 2026 rerun |
| [`tests/`](tests) | Unit tests and checks of thesis Tables 1, 3, 4 and 5 against the public data |

## Reproduce

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[analysis,plotting]'
python -m unittest discover -s tests
news-thesis analyze --input data/release/sample_labels.csv.gz --output build/aggregated
python scripts/plot_findings.py
```

`analyze` rebuilds the tables in `data/aggregated/` byte for byte. The German BERT rerun ([protocol](experiments/rerun_2026/protocol.json), [loss](figures/bert_rerun_loss.png), [validation F1](figures/bert_rerun_validation_f1.png)) needs the article text and `requirements-rerun.lock`; it reuses the thesis test set, so it is not an independent evaluation.

The original notebooks and scrapers are kept at tag [`thesis-2024`](https://github.com/judithfarkas/german-news-paywalls-sentiment/tree/thesis-2024), without collected data or notebook outputs.

## Citation

```bibtex
@mastersthesis{dustdar2024behind,
  author = {Dustdar, Anna and Farkas, Judith},
  title  = {What's behind the wall? {A} content and sentiment analysis of soft paywall versus freely available articles in four major {German} media sources},
  school = {University of Cologne},
  year   = {2024},
  month  = feb
}
```

## License

Code: [MIT](LICENSE). The thesis, the research data and the publishers' content are not covered by the code license.
