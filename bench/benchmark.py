"""How fast is the scorer, and what does batching buy?

Scores the same transactions at several batch sizes against a real Redis server
and the saved model, starting from empty card history each time, and reports:

- throughput: messages scored per second (one worker process);
- batch latency: how long one batch takes to process, p50/p95/p99. A message's
  processing latency is at most its batch's latency, since results are
  published when the batch finishes;
- for one batch size, where the time goes (parse, Redis, features, model).

It measures the scorer itself. Pub/Sub delivery time is not included: in a
deployment, end-to-end latency = time waiting to be pulled + batch latency.

Usage (needs data/fraudTest.csv; the Redis database is cleared):
    REDIS_URL=redis://localhost:6379/15 python -m bench.benchmark
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import redis

from pipeline.replay import load_records
from pipeline.scorer import Scorer, parse_message
from pipeline.state import RedisCardStore

ROOT = Path(__file__).resolve().parents[1]
START, END = "2020-07-01", "2020-07-08"
BATCH_SIZES = (1, 10, 50, 100, 500)
BREAKDOWN_BATCH = 100


def percentiles(values_ms):
    p50, p95, p99 = np.percentile(values_ms, [50, 95, 99])
    return {"p50_ms": round(float(p50), 2), "p95_ms": round(float(p95), 2), "p99_ms": round(float(p99), 2)}


def run(client, bundle, messages, batch_size):
    client.flushdb()
    store = RedisCardStore(client, prefix="bench:")
    scorer = Scorer(bundle, store, publish_alert=lambda d: None, publish_dead_letter=lambda d: None)
    batch_ms = []
    started = time.perf_counter()
    for i in range(0, len(messages), batch_size):
        t0 = time.perf_counter()
        scorer.handle_batch([(m, None) for m in messages[i:i + batch_size]])
        batch_ms.append((time.perf_counter() - t0) * 1000)
    elapsed = time.perf_counter() - started
    return {"batch_size": batch_size, "messages_per_s": round(len(messages) / elapsed),
            **percentiles(batch_ms)}


def breakdown(client, bundle, messages, batch_size):
    """Time each stage of handle_batch separately, per message."""
    client.flushdb()
    store = RedisCardStore(client, prefix="bench:")
    scorer = Scorer(bundle, store, publish_alert=lambda d: None, publish_dead_letter=lambda d: None)
    totals = {"parse": 0.0, "redis": 0.0, "features": 0.0, "model": 0.0}
    for i in range(0, len(messages), batch_size):
        chunk = messages[i:i + batch_size]
        t0 = time.perf_counter()
        txns = [parse_message(m) for m in chunk]
        t1 = time.perf_counter()
        recs = store.process_many(txns)
        t2 = time.perf_counter()
        X = np.asarray([scorer.features(t, r.stats) for t, r in zip(txns, recs)], dtype=np.float32)
        t3 = time.perf_counter()
        scorer.model.predict_proba(X)
        t4 = time.perf_counter()
        for key, dt in zip(totals, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            totals[key] += dt
    return {f"{k}_ms_per_message": round(v / len(messages) * 1000, 4) for k, v in totals.items()}


def main() -> None:
    client = redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/15"))
    bundle = joblib.load(ROOT / "model" / "model.joblib")
    records = load_records(str(ROOT / "data" / "fraudTest.csv"), START, END)
    messages = [json.dumps(r).encode() for r in records]
    print(f"{len(messages)} transactions ({START} to {END}), Redis {client.info()['redis_version']}")

    rows = []
    for size in BATCH_SIZES:
        row = run(client, bundle, messages, size)
        rows.append(row)
        print(f"batch {size:>4}: {row['messages_per_s']:>7} msg/s | batch latency "
              f"p50 {row['p50_ms']} ms, p95 {row['p95_ms']} ms, p99 {row['p99_ms']} ms")

    parts = breakdown(client, bundle, messages, BREAKDOWN_BATCH)
    print(f"time per message at batch {BREAKDOWN_BATCH}: {parts}")

    out = {"transactions": len(messages), "period": [START, END], "results": rows,
           "breakdown_batch_size": BREAKDOWN_BATCH, "breakdown": parts,
           "note": "one worker process; excludes Pub/Sub delivery time"}
    (ROOT / "bench" / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    client.flushdb()


if __name__ == "__main__":
    main()
