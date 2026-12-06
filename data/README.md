# Data

No article text is published. URL slugs contain the publishers' wording; links may have changed since collection.

## `release/`

Article links and labels for re-downloading the articles. `manifest.json` lists row counts and SHA-256 checksums of all inputs and outputs.

| File | Rows | Columns |
|---|---|---|
| `sample_labels.csv.gz` | 102,161 | Sentiment sample (thesis Table 4): link, outlet, timestamp, section, Plus, agency flag, word count, fine-tuned GPT labels for headline and abstract |
| `gold_labels.csv` | 1,785 | Human-coded consensus labels with the BERT split (1,070 train / 268 validation / 447 test) |
| `corpus_links.csv.gz` | 673,233 | All collected links: outlet, timestamp, section, Plus, word count, `Stage`, `In Sample` |

Labels: −1 negative, 0 neutral, 1 positive. `Plus` = 1 marks the publisher's premium label; `Plus` = 0 may still be metered. Agency flags are unknown for Bild.

`Stage=cleaned` rows are the cleaned outlet datasets: Spiegel matches thesis Table 1 exactly; Bild and Welt contain 4 and 5 more articles. The cleaned SZ list (410,993 articles) was not preserved, so SZ rows are the 422,767 raw links it was cleaned from (`Stage=raw`; 461 without a date).

## `aggregated/`

Text-free tables from the sentiment sample and the model-validation counts (confusion matrices: reference rows, prediction columns, ordered negative, neutral, positive). Rebuild with `news-thesis analyze --input data/release/sample_labels.csv.gz`.

Thesis Table 3 prints macro precision 0.63/0.68 and recall 0.65/0.73 for fine-tuned GPT (headlines/abstracts); its archived predictions give 0.81/0.82 and 0.69/0.76. Accuracy and F1 match, as do all four scores for GerVADER and German BERT. `tests/test_thesis_numbers.py` checks the printed numbers that the public data can reproduce.

Raw article files, saved HTML, training examples and API results belong in the git-ignored `private/` folder; `news-thesis release --help` shows how the release is rebuilt from them.
