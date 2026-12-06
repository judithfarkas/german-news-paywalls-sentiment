# What's behind the wall?

Research code for the joint master's thesis by **Anna Dustdar and Judith Farkas**, University of Cologne (2024).

**[Read the master's thesis](thesis/master-thesis.pdf)**

The package consolidates archive parsing, cleaning, descriptive analysis, regression, German BERT fine-tuning, and sentiment evaluation.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[analysis,collection]'
news-thesis evaluate
python -m unittest discover -s tests -v
```

For the documented BERT rerun, install `requirements-rerun.lock`; see `news-thesis prepare-splits --help` and `python scripts/run_bert_rerun.py --help`. Private article data and checkpoints remain ignored by Git.

![BERT rerun: training and validation loss](figures/bert_rerun_loss.png)

*New single-seed reruns: 1,070 training / 268 validation / 447 test articles per task, three fixed epochs. Losses use the same checkpoint in evaluation mode. Epoch 0 is before fine-tuning. [Validation macro-F1](figures/bert_rerun_validation_f1.png) · [Protocol and provenance](experiments/rerun_2026/protocol.json) · [Numerical curves](experiments/rerun_2026/learning_curves.csv).*

Historical test reuse and scarce positive examples limit interpretation; these are not new independent blind evaluations. The archived five-epoch curve remains separately documented in `experiments/bert_headline_training/`.

Code: MIT. The thesis and third-party newspaper content are excluded from the code license.
