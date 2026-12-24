"""Replay the dataset as a stream of transaction messages, in time order.

Faults can be injected on purpose, to test the scorer the way real systems
misbehave:
    --duplicates 0.01   1% of messages are sent twice (up to a minute apart)
    --delays 0.005      0.5% of messages arrive late, by up to --max-delay seconds

Messages carry only the fields the scorer needs. The fraud label is never sent;
evaluation joins results back to the dataset by transaction ID.

Usage (with the Pub/Sub emulator running, see docker-compose.yml):
    python -m pipeline.replay --csv data/fraudTest.csv --start "2020-07-01" --end "2020-07-02" \
        --speed 3600 --duplicates 0.01 --delays 0.005
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from dataclasses import dataclass

from pipeline.features import parse_time

FIELDS = (
    "trans_num", "cc_num", "trans_date_trans_time", "amt", "category",
    "lat", "long", "merch_lat", "merch_long", "city_pop", "dob",
)
NUMERIC = {"amt", "lat", "long", "merch_lat", "merch_long", "city_pop"}


@dataclass(frozen=True)
class Scheduled:
    send_time: float  # in event time (seconds since the epoch)
    data: bytes
    kind: str  # "normal", "duplicate" or "delayed"


def load_records(path: str, start: str | None = None, end: str | None = None) -> list[dict]:
    """Rows between start (inclusive) and end (exclusive), sorted by transaction time."""
    lo = parse_time(start if " " in (start or "") else f"{start} 00:00:00") if start else None
    hi = parse_time(end if " " in (end or "") else f"{end} 00:00:00") if end else None
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ts = parse_time(row["trans_date_trans_time"])
            if (lo is not None and ts < lo) or (hi is not None and ts >= hi):
                continue
            rec = {k: (float(row[k]) if k in NUMERIC else row[k]) for k in FIELDS}
            rows.append((ts, rec))
    rows.sort(key=lambda p: p[0])
    return [rec for _, rec in rows]


def plan(records: list[dict], duplicates: float = 0.0, delays: float = 0.0,
         max_delay: float = 300.0, seed: int = 0) -> list[Scheduled]:
    """The order messages are sent in, with duplicates and delays injected."""
    rng = random.Random(seed)
    out = []
    for rec in records:
        ts = parse_time(rec["trans_date_trans_time"])
        data = json.dumps(rec).encode()
        if rng.random() < delays:
            out.append(Scheduled(ts + rng.uniform(1.0, max_delay), data, "delayed"))
        else:
            out.append(Scheduled(ts, data, "normal"))
        if rng.random() < duplicates:
            out.append(Scheduled(ts + rng.uniform(0.0, 60.0), data, "duplicate"))
    out.sort(key=lambda s: s.send_time)  # stable: ties keep dataset order
    return out


def run(schedule: list[Scheduled], publish, speed: float = 0.0, sleep=time.sleep) -> int:
    """Publish each message. speed = event seconds per real second (0 = as fast as possible)."""
    if not schedule:
        return 0
    started, first = time.monotonic(), schedule[0].send_time
    for item in schedule:
        if speed > 0:
            wait = (item.send_time - first) / speed - (time.monotonic() - started)
            if wait > 0:
                sleep(wait)
        publish(item.data)
    return len(schedule)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/fraudTest.csv")
    p.add_argument("--start", help="first day, e.g. 2020-07-01")
    p.add_argument("--end", help="day after the last, e.g. 2020-07-02")
    p.add_argument("--speed", type=float, default=3600.0, help="event seconds per real second; 0 = no waiting")
    p.add_argument("--duplicates", type=float, default=0.0)
    p.add_argument("--delays", type=float, default=0.0)
    p.add_argument("--max-delay", type=float, default=300.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--project", default=os.environ.get("PUBSUB_PROJECT", "local-project"))
    args = p.parse_args()

    from pipeline.broker import TRANSACTIONS, PubSubBroker

    broker = PubSubBroker(args.project)
    broker.ensure()
    records = load_records(args.csv, args.start, args.end)
    schedule = plan(records, args.duplicates, args.delays, args.max_delay, args.seed)
    kinds = {k: sum(s.kind == k for s in schedule) for k in ("normal", "delayed", "duplicate")}
    print(json.dumps({"event": "replay_start", "transactions": len(records), **kinds}), flush=True)
    sent = run(schedule, lambda data: broker.publish(TRANSACTIONS, data), speed=args.speed)
    print(json.dumps({"event": "replay_done", "messages_sent": sent}), flush=True)


if __name__ == "__main__":
    main()
