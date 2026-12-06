# Data

`aggregated/` contains text-free group statistics from the historical 102,161-article sentiment sample and archived model-evaluation counts. The full thesis corpus contained 661,450 articles (2019-2022); the constructed sample deliberately downsamples SZ agency content.

`plus=1` is the publisher premium marker; Standard (`plus=0`) may include metered access. Non-neutral means negative or positive, not emotional intensity. Agency flags are entirely missing for Bild and remain unknown.

Keep raw article CSVs, saved HTML, training examples, and API results in the ignored `private/` directory. To rebuild tables: `news-thesis analyze --input data/private/sentiment_final_all.csv`. Model matrices are reference rows / prediction columns, ordered Negative, Neutral, Positive; test sets were reused during historical development.
