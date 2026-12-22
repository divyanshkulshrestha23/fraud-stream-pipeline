# Fraud Stream Pipeline

Real-time card fraud scoring that uses each card's recent history, not just the transaction in front of it.

Work in progress. Done so far: the shared feature code, the offline model, and an ablation that measures what history features add. Next: the streaming pipeline (Pub/Sub, per-card state, scoring, alerts) and a monitoring dashboard.

## Why history matters

A single transaction says little on its own. Fraud often shows up as a pattern: a burst of transactions on one card, an amount far above what the card usually spends, or a purchase category the card has never used. Those signals only exist if the pipeline remembers each card's recent activity, which is what this project's streaming design is built around.

## Results so far

Each model was trained with and without the history features. Settings were chosen on the validation split; the test split was used only for the numbers below.

| Model | Features | Test PR-AUC | Recall at 0.5% alert rate | Precision at 0.5% alert rate |
|---|---|---|---|---|
| Logistic regression | Static only | 0.211 | 44.5% | 34.3% |
| Logistic regression | Static + history | 0.565 | 57.2% | 44.1% |
| Gradient boosting | Static only | 0.861 | 84.4% | 65.1% |
| **Gradient boosting** | **Static + history** | **0.969** | **96.4%** | **74.4%** |

History features improved both model types. With gradient boosting, flagging the riskiest 0.5% of transactions catches 96.4% of fraud instead of 84.4%.

The learning rate mattered a lot for gradient boosting: at 0.1 it scored about 0.61 validation PR-AUC with history features, and at 0.05 about 0.98. Every setting tried is recorded in `model/metrics.json`.

## Features

All features are computed by `pipeline/features.py`, which both training and the stream use, so the model sees the same features in both places (no training/serving skew).

- **Static** (from the transaction alone): amount, time of day, whether it is at night, cardholder age, city population, distance from the cardholder's home to the merchant, and purchase category.
- **History** (from the card's earlier transactions only): number of earlier transactions, time since the last one, transactions in the last hour and day, amount spent in the last day, this amount compared with the card's average, and whether the category is new for the card.

History features only ever use transactions before the current one.

## Data

The [Credit Card Transactions Fraud Detection dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) on Kaggle, released under CC0 (public domain). It is **simulated** data generated with the Sparkov data generator, not real card transactions: about 1,000 cardholders and 800 merchants, from January 2019 to December 2020. Results on simulated data are likely to be higher than on real transactions.

Splits are by time and never shuffled:

| Split | Period | Transactions | Fraud rate |
|---|---|---|---|
| Fit | Jan 2019 – Dec 2019 | 924,850 | 0.56% |
| Validation | Jan 2020 – Jun 2020 | 371,825 | 0.62% |
| Test | Jun 2020 – Dec 2020 | 555,719 | 0.39% |

The data is not committed. Download `fraudTrain.csv` and `fraudTest.csv` into `data/` to retrain.

## Running

```bash
pip install -r requirements.txt
python model/train.py   # about 4 minutes; writes model/model.joblib and model/metrics.json
pytest
```

## Layout

```
pipeline/features.py   shared feature code (static + per-card history)
model/train.py         offline training, settings search and ablation
model/metrics.json     all results, including every setting tried
tests/                 feature tests
```
