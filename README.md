# What's behind the wall?

Research code for the joint master's thesis by **Anna Dustdar and Judith Farkas**, University of Cologne (2024).

**[Read the master's thesis](thesis/master-thesis.pdf)**

The Python package consolidates archive parsing, data cleaning, descriptive analysis, regression, and sentiment evaluation. Duplicate notebooks, obsolete experiments, private credentials, and the old Git history are omitted.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[analysis,collection]'
news-thesis figures
news-thesis evaluate
python -m unittest discover -s tests -v
```

Use `news-thesis --help` and each subcommand's `--help` for private CSV inputs. The included aggregates reproduce selected figures; full scraping, manual corrections, model training, and private article data are not bundled. Historical HTML selectors are retained for saved pages; current website compatibility is unverified.

Code: MIT. The thesis and third-party newspaper content are excluded from the code license.
