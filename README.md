# Fraud Stream Pipeline

[![tests](https://github.com/divyanshkulshrestha23/fraud-stream-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/divyanshkulshrestha23/fraud-stream-pipeline/actions/workflows/tests.yml)

Real-time card fraud scoring that uses each card's recent history, not just the transaction in front of it.

Transactions arrive as Pub/Sub messages. A scorer keeps each card's recent history in Redis, scores every transaction with a gradient boosting model, and publishes alerts. It gives the same scores as offline scoring, and stays correct when messages are duplicated, arrive late or are malformed.

- **History features catch more fraud:** at a 0.5% alert rate, 96.4% of fraud caught instead of 84.4% (test PR-AUC 0.969 vs 0.861).
- **The stream matches offline scoring exactly:** identical scores on a week of data (20,050 transactions), each scored exactly once.
- **Correct under real-world mess:** with 5% duplicate and 5% delayed messages, alerts were identical to a clean run.
- **Fast:** about 5,400 messages per second per worker with batches of 100, each batch done within 30 ms (p99).
- **Monitored:** a dashboard over the six-month test period shows threshold drift, and that a label-free rolling threshold catches 92% of fraud instead of 76%, at the cost of precision when fraud becomes rare.

## Why history matters

A single transaction says little on its own. Fraud often shows up as a pattern: a burst of transactions on one card, an amount far above what the card usually spends, or a purchase category the card has never used. Those signals only exist if the pipeline remembers each card's recent activity, which is what this project's streaming design is built around.

## Model results

Each model was trained with and without the history features. Settings were chosen on the validation split; the test split was used only for the numbers below.

| Model | Features | Test PR-AUC | Recall at 0.5% alert rate | Precision at 0.5% alert rate |
|---|---|---|---|---|
| Logistic regression | Static only | 0.211 | 44.5% | 34.3% |
| Logistic regression | Static + history | 0.565 | 57.2% | 44.1% |
| Gradient boosting | Static only | 0.861 | 84.4% | 65.1% |
| **Gradient boosting** | **Static + history** | **0.969** | **96.4%** | **74.4%** |

History features improved both model types. With gradient boosting, flagging the riskiest 0.5% of transactions catches 96.4% of fraud instead of 84.4%.

The learning rate mattered a lot for gradient boosting: at 0.1 it scored about 0.61 validation PR-AUC with history features, and at 0.05 about 0.98. Every setting tried is recorded in `model/metrics.json`.

## Streaming pipeline

```
Replayer ──► Pub/Sub "transactions" ──► Scorer ──► Pub/Sub "alerts"
                                          │  │
                                 Redis card state   Pub/Sub "dead-letter"
```

For each message, the scorer (`pipeline/scorer.py`):

1. **Validates it.** Missing fields, non-numbers, booleans, NaN, negative amounts and bad dates go to the dead-letter topic with the reason, and are acknowledged so they are not redelivered forever.
2. **Reads and updates the card's history in Redis, atomically.** One Lua script (`pipeline/state.py`) checks for a duplicate, reads the card's history before this transaction, and records it. No other worker can interleave for the same card.
3. **Builds features with the same code training used,** and scores with the saved model.
4. **Publishes an alert** if the score reaches the threshold, with only the last four digits of the card.
5. **Logs one JSON line** with the transaction ID, score, alert, duplicate and lateness flags, and latency since publish.

The message is acknowledged only after all of this succeeds. If anything fails (Redis down, alert publish failed), it is not acknowledged and Pub/Sub redelivers it.

### Correctness under real-world mess

| Problem | What happens |
|---|---|
| **Duplicate delivery** (Pub/Sub delivers at least once) | The transaction ID is remembered for 7 days. A duplicate gets the facts recorded the first time, so it gets exactly the same features and score, and the card's history is not changed twice. |
| **Crash after scoring, before acknowledging** | The redelivered message is treated as a duplicate and scored identically. Its alert is published only if it was not published before. |
| **Late or out-of-order events** | History windows are kept by transaction time (a Redis sorted set), not arrival order, so a late transaction still sees the right hour and day. Up to 10 minutes late is normal; later than that is still scored but flagged `too_late`, because older history is pruned. |
| **Malformed messages** | Sent to the dead-letter topic with the reason; they never crash the scorer. |

Alerts are at-least-once: if the scorer crashes between publishing an alert and recording it, the alert can be sent twice, with the same transaction ID, so consumers can drop repeats.

Known approximation: a late transaction's lifetime totals (count, average amount, categories seen) include any later transactions that arrived before it, and the transaction that overtook it is scored without it. Pub/Sub ordering keys (one per card) would remove this.

### Verified results

`tests/test_end_to_end.py` replays real test-period data through the whole pipeline, with real Redis, and compares with offline scoring of the same transactions:

| Check (1–7 July 2020, 20,050 transactions) | Result |
|---|---|
| Clean replay: scores vs offline scoring | Identical (max difference 0), each transaction scored exactly once |
| Same replay in batches of 100 | Identical to offline scoring, same alerts |
| 5% duplicate deliveries (1,032) | Same scores, alerts identical to the clean run (61 of 61) |
| 5% duplicates + 5% random delays + 20 forced same-card reorderings | Each transaction scored once; 29 late events, all within 10 minutes; 48 scores shifted slightly; alerts identical to the clean run (61 of 61) |

A live run on the Pub/Sub emulator with Redis (1 July 2020, 1,854 transactions with 1% duplicates and 0.5% delays) scored all 1,874 messages, detected all 20 duplicates and sent nothing to the dead-letter topic.

The Redis features were also checked against the training code on random streams with bursts: the largest difference was 2 × 10⁻¹⁵, floating-point rounding.

### Findings

- **The alert threshold doesn't carry over between periods.** It is set on validation scores to flag 0.5% of transactions, but on the test period it flags only 0.30%: precision 99.4%, recall 76.2%, instead of 96.4% recall at a true 0.5%. Fraud is rarer in the test period (0.39% vs 0.62%), so fewer transactions score above a cut-off chosen on the earlier period. A deployed system needs to monitor its alert rate and recalibrate the threshold.
- **Scoring one message at a time was dominated by the model call** (2.2 ms of about 2.5 ms per message), so the scorer now works in batches. See below.

### Throughput and latency

The scorer pulls up to 100 messages at a time and handles them with one Redis round trip (the per-card scripts are pipelined and still run in order) and one model call. Results are identical to scoring one at a time, and a failed batch is redelivered whole, which the duplicate handling makes safe.

`bench/benchmark.py` scores a week of test data (20,050 transactions) at each batch size, from empty card history, with one worker process on a 2-CPU machine and a local Redis server:

| Batch size | Messages per second | Batch latency p50 | p95 | p99 |
|---|---|---|---|---|
| 1 | 240 | 3.9 ms | 5.9 ms | 6.8 ms |
| 10 | 2,060 | 5.1 ms | 5.7 ms | 6.3 ms |
| 50 | 4,076 | 11.2 ms | 24.3 ms | 27.2 ms |
| **100 (default)** | **5,360** | **18.2 ms** | **25.9 ms** | **30.4 ms** |
| 500 | 7,305 | 69.7 ms | 75.2 ms | 77.1 ms |

Batches of 100 are about 22 times faster than one at a time, and every message in a batch is scored within about 30 ms of the batch starting (p99). At batch 100, each message costs about 0.08 ms in Redis, 0.06 ms in the model, 0.02 ms parsing and 0.01 ms building features. These numbers exclude Pub/Sub delivery: in a deployment, end-to-end latency adds the time a message waits to be pulled.

## Monitoring

`monitor/run_monitoring.py` replays all 1,852,394 transactions (January 2019 to December 2020) through the batched scorer and Redis, so every card has its full history, and reports the test period, which the model never saw. The stream's PR-AUC on the test period is 0.9692, the same as offline training. `monitor/plot.py` draws the dashboard from `monitor/daily_metrics.csv`:

![Monitoring dashboard](docs/monitoring.png)

It compares two ways of setting the alert threshold over the test period (555,719 transactions, 2,145 frauds). A drift warning is raised when the 7-day alert rate is more than 25% away from the 0.5% target.

| Threshold | Alert rate | Recall | Precision | Days with a drift warning |
|---|---|---|---|---|
| Fixed: set once on validation scores | 0.30% | 76.2% | 99.4% | 127 of 188 |
| Rolling: re-set every day from the previous 7 days' scores, no labels needed | 0.50% | 91.7% | 71.3% | 66 of 188 |

What it shows:

- **The fixed threshold runs below target.** Its alert rate stays under 0.5% almost all the time, so it misses about a quarter of fraud, though nearly every alert is real.
- **The rolling threshold keeps the alert budget but over-alerts when fraud becomes rare.** In December, transactions doubled (139,538) while fraud fell to 0.19% of transactions, against 0.37% to 0.55% in other months. The rolling threshold still flagged 0.5%, and its precision for the month fell to 38%.
- **Neither is right on its own.** A fixed alert budget suits a fraud team with fixed review capacity; a fixed score cut-off keeps precision stable when the fraud rate changes. A deployed system should watch the alert rate and score distribution live (no labels needed) and recalibrate once fraud labels, such as chargebacks, arrive.
- **Latency stayed flat:** the daily p95 of batch processing time ranged from 17 to 42 ms; over the whole period, p50 17 ms, p95 26 ms, p99 30 ms per batch of 100.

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

**Train and test:**

```bash
pip install -r requirements-dev.txt
python model/train.py   # about 5 minutes; writes model/model.joblib and model/metrics.json
pytest                  # end-to-end tests are skipped if data/ is empty
REDIS_URL=redis://localhost:6379/15 pytest tests/test_end_to_end.py -s   # a week of data against real Redis (clears that database)
REDIS_URL=redis://localhost:6379/15 python -m bench.benchmark            # throughput and latency by batch size (clears that database)
REDIS_URL=redis://localhost:6379/15 python -m monitor.run_monitoring     # replay everything, daily monitoring metrics (about 6 minutes)
python -m monitor.plot                                                    # draw docs/monitoring.png
```

**Run the pipeline locally with Docker Compose** (Pub/Sub emulator + Redis + scorer; no Google Cloud account needed):

```bash
docker compose up --build -d          # emulator, Redis and the scorer
docker compose run --rm replayer      # stream 1 July 2020 at 3600x, with 1% duplicates and 0.5% delays
docker compose run --rm reader alerts # print the alerts raised
docker compose logs -f scorer         # one JSON line per transaction
docker compose down
```

The emulator image is about 450 MB; if pulling it is slow, run the same pipeline without Compose.

**Run without Docker Compose** (for example in Cloud Shell, which has the Pub/Sub emulator and Docker for Redis):

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
export PUBSUB_EMULATOR_HOST=localhost:8085 PUBSUB_PROJECT=local-project REDIS_URL=redis://localhost:6379/0

nohup gcloud beta emulators pubsub start --project=local-project --host-port=localhost:8085 > emulator.log 2>&1 &
docker run -d --name redis -p 6379:6379 redis:7-alpine
nohup python -m pipeline.run_scorer > scorer.log 2>&1 &

python -m pipeline.replay --start 2020-07-01 --end 2020-07-02 --speed 3600 --duplicates 0.01 --delays 0.005
python -m pipeline.read_topic alerts
tail scorer.log

pkill -f run_scorer; pkill -f cloud-pubsub-emulator; docker rm -f redis   # stop everything
```

The replayer's options (`python -m pipeline.replay --help`) set the date range, speed, and duplicate and delay rates.

## Layout

```
pipeline/features.py    shared feature code (static + per-card history)
pipeline/state.py       per-card history in Redis (atomic Lua script, duplicates, late events)
pipeline/scorer.py      validates, scores and alerts on one message
pipeline/broker.py      Pub/Sub wrapper and an in-memory stand-in for tests
pipeline/replay.py      replays the dataset as a stream, with duplicates and delays
pipeline/run_scorer.py  runs the scorer against Pub/Sub and Redis (--batch-size, default 100)
bench/benchmark.py      throughput and latency by batch size; results in bench/results.json
monitor/                full replay, daily monitoring metrics, threshold comparison, dashboard chart
model/train.py          offline training, settings search, ablation, alert threshold
model/metrics.json      all results, including every setting tried
tests/                  feature, state, scorer, replay and end-to-end tests
docker-compose.yml      local pipeline
```

## Roadmap

- Recalibrate the threshold with delayed fraud labels, and compare with the label-free rolling threshold.
- Pub/Sub ordering keys per card, so a card's transactions always arrive in order.
- Deploy the scorer on Cloud Run or GKE with Memorystore for Redis, and export the monitoring metrics to Cloud Monitoring.
