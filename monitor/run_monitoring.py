"""Replay the whole dataset through the streaming scorer and compute monitoring metrics.

Every transaction from January 2019 to December 2020 goes through the same
batched scorer and Redis state the live pipeline uses, so each card has its full
history (exactly as in training). Metrics are reported for the test period only
(21 June to 31 December 2020), which the model never saw.

For each day it records what a monitoring dashboard would show:
- volume, alerts and alert rate against the 0.5% target;
- precision and recall, once fraud labels are known (in production labels arrive
  days or weeks later, from chargebacks and investigations);
- processing latency per batch;
- the same alert rate, precision and recall under a *rolling* threshold that is
  re-set every day from the previous 7 days' scores. It needs no labels, so it
  could run live, and shows whether recalibration fixes threshold drift.

Usage (needs data/fraudTrain.csv and data/fraudTest.csv; clears the Redis database):
    REDIS_URL=redis://localhost:6379/15 python -m monitor.run_monitoring
Writes data/monitor_scores.csv.gz (large, not committed), monitor/daily_metrics.csv
and monitor/summary.json.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import redis
from sklearn.metrics import average_precision_score

from pipeline.replay import FIELDS, NUMERIC
from pipeline.scorer import Scorer
from pipeline.state import RedisCardStore

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "monitor"
BATCH_SIZE = 100
TARGET_ALERT_RATE = 0.005
ROLLING_DAYS = 7
# Raise a drift warning when the 7-day alert rate is more than 25% away from target.
DRIFT_TOLERANCE = 0.25


def load() -> pd.DataFrame:
    parts = []
    for name, split in (("fraudTrain.csv", "train"), ("fraudTest.csv", "test")):
        df = pd.read_csv(DATA / name, usecols=list(FIELDS) + ["is_fraud"], dtype={"cc_num": str})
        df["split"] = split
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["time"] = pd.to_datetime(df["trans_date_trans_time"])
    return df.sort_values("time", kind="stable").reset_index(drop=True)


def messages(df: pd.DataFrame) -> list[bytes]:
    cols = {k: (df[k].astype(float).tolist() if k in NUMERIC else df[k].astype(str).tolist())
            for k in FIELDS}
    return [json.dumps({k: cols[k][i] for k in FIELDS}).encode() for i in range(len(df))]


def score_stream(df: pd.DataFrame, client) -> pd.DataFrame:
    client.flushdb()
    bundle = joblib.load(ROOT / "model" / "model.joblib")
    store = RedisCardStore(client, prefix="monitor:")
    scorer = Scorer(bundle, store, publish_alert=lambda d: None, publish_dead_letter=lambda d: None)
    msgs = messages(df)
    scores = np.empty(len(msgs))
    batch_ms = np.empty(len(msgs))
    started = time.perf_counter()
    for i in range(0, len(msgs), BATCH_SIZE):
        t0 = time.perf_counter()
        results = scorer.handle_batch([(m, None) for m in msgs[i:i + BATCH_SIZE]])
        elapsed = (time.perf_counter() - t0) * 1000
        scores[i:i + len(results)] = [r.score for r in results]
        batch_ms[i:i + len(results)] = elapsed
    print(f"scored {len(msgs):,} transactions in {time.perf_counter() - started:.0f}s")
    out = df[["trans_num", "time", "split", "is_fraud"]].copy()
    out["score"] = scores
    out["batch_ms"] = batch_ms
    out.attrs["threshold"] = float(bundle["threshold"])
    return out


def rolling_thresholds(scored: pd.DataFrame) -> pd.Series:
    """For each day, the score above which the riskiest 0.5% of the previous 7 days fell."""
    day = scored["time"].dt.normalize()
    days = sorted(day[scored["split"] == "test"].unique())
    thresholds = {}
    for d in days:
        window = scored.loc[(day >= d - pd.Timedelta(days=ROLLING_DAYS)) & (day < d), "score"]
        thresholds[d] = float(np.quantile(window, 1 - TARGET_ALERT_RATE))
    return pd.Series(thresholds)


def precision_recall(flagged: pd.Series, fraud: pd.Series) -> tuple[float, float]:
    tp = int((flagged & fraud).sum())
    return (tp / max(int(flagged.sum()), 1), tp / max(int(fraud.sum()), 1))


def daily_metrics(scored: pd.DataFrame, fixed: float) -> tuple[pd.DataFrame, dict]:
    test = scored[scored["split"] == "test"].copy()
    test["day"] = test["time"].dt.normalize()
    rolling = rolling_thresholds(scored)
    test["rolling_threshold"] = test["day"].map(rolling)
    test["alert_fixed"] = test["score"] >= fixed
    test["alert_rolling"] = test["score"] >= test["rolling_threshold"]
    fraud = test["is_fraud"] == 1

    rows = []
    for d, g in test.groupby("day"):
        f = g["is_fraud"] == 1
        rows.append({
            "day": d.date().isoformat(),
            "transactions": len(g),
            "frauds": int(f.sum()),
            "alerts_fixed": int(g["alert_fixed"].sum()),
            "alerts_rolling": int(g["alert_rolling"].sum()),
            "caught_fixed": int((g["alert_fixed"] & f).sum()),
            "caught_rolling": int((g["alert_rolling"] & f).sum()),
            "rolling_threshold": round(float(g["rolling_threshold"].iloc[0]), 6),
            "batch_ms_p50": round(float(np.percentile(g["batch_ms"], 50)), 2),
            "batch_ms_p95": round(float(np.percentile(g["batch_ms"], 95)), 2),
            "batch_ms_p99": round(float(np.percentile(g["batch_ms"], 99)), 2),
        })
    daily = pd.DataFrame(rows)

    def seven_day_rate(col):
        return daily[col].rolling(7).sum() / daily["transactions"].rolling(7).sum()

    lo, hi = TARGET_ALERT_RATE * (1 - DRIFT_TOLERANCE), TARGET_ALERT_RATE * (1 + DRIFT_TOLERANCE)
    summary = {
        "test_period": [daily["day"].iloc[0], daily["day"].iloc[-1]],
        "transactions": int(len(test)),
        "frauds": int(fraud.sum()),
        "stream_test_pr_auc": round(float(average_precision_score(fraud, test["score"])), 4),
        "target_alert_rate": TARGET_ALERT_RATE,
        "drift_rule": f"7-day alert rate outside {lo:.3%}-{hi:.3%}",
        "batch_ms_overall": {f"p{q}": round(float(np.percentile(test["batch_ms"], q)), 2) for q in (50, 95, 99)},
    }
    for name, col in (("fixed", "alert_fixed"), ("rolling", "alert_rolling")):
        precision, recall = precision_recall(test[col], fraud)
        rate7 = seven_day_rate(f"alerts_{name}")
        summary[f"{name}_threshold"] = {
            "alert_rate": round(float(test[col].mean()), 5),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "days_with_drift_warning": int(((rate7 < lo) | (rate7 > hi)).sum()),
        }
    summary["fixed_threshold"]["value"] = fixed
    return daily, summary


def main() -> None:
    client = redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/15"))
    df = load()
    scored = score_stream(df, client)
    client.flushdb()
    scored.to_csv(DATA / "monitor_scores.csv.gz", index=False)
    daily, summary = daily_metrics(scored, scored.attrs["threshold"])
    daily.to_csv(OUT / "daily_metrics.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
