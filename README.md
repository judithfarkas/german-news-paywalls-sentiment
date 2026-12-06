# What's behind the wall?

Research code for the joint master's thesis by **Anna Dustdar and Judith Farkas**, University of Cologne (2024).

**[Read the master's thesis](thesis/master-thesis.pdf)**

The package consolidates archive parsing, cleaning, descriptive analysis, regression, German BERT fine-tuning, and sentiment evaluation from the original research notebooks.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[analysis,collection]'
news-thesis evaluate
python -m unittest discover -s tests -v
```

For BERT training, install `pip install -e '.[training]'` and run `news-thesis train-bert --help`. The trainer retains the historical baseline settings; explicit split checks, seeding, and run metadata are refactoring additions. Archived model scores describe historical evaluations.

Private article data and model weights are not bundled. Historical HTML selectors are retained for saved pages.

![Historical German BERT training loss](figures/bert_headline_training_loss.png)

*Five-epoch training loss reconstructed from original saved logs; no validation curve was recorded. [Data and provenance](experiments/bert_headline_training/provenance.json). Replot with `python scripts/plot_training_loss.py` after installing `.[plotting]`.*

Code: MIT. The thesis and third-party newspaper content are excluded from the code license.
