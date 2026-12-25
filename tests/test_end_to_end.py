"""End-to-end checks on real data: replay two days through the whole pipeline.

Needs data/fraudTest.csv and model/model.joblib, so it is skipped when the data
is not downloaded (for example in CI). Run it with: pytest tests/test_end_to_end.py -s

Both the stream and the offline reference start with empty card history at the
start of the slice, so their features must agree exactly.

Set REDIS_URL (e.g. redis://localhost:6379/15) to run against a real Redis server,
which is much faster than the in-process fake and replays a longer slice. The
database it points at is cleared.
"""

import json
import os
from pathlib import Path

import fakeredis
import joblib
import numpy as np
import pytest

from pipeline.broker import InMemoryBroker
from pipeline.features import FEATURE_NAMES, FeatureBuilder, from_record
from pipeline.features import parse_time
from pipeline.replay import Scheduled, load_records, plan
from pipeline.scorer import Scorer
from pipeline.state import RedisCardStore

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fraudTest.csv"
MODEL = ROOT / "model" / "model.joblib"
REDIS_URL = os.environ.get("REDIS_URL")
# A week with a real Redis server, two days with the slower in-process fake.
START, END = ("2020-07-01", "2020-07-08") if REDIS_URL else ("2020-07-01", "2020-07-03")

pytestmark = pytest.mark.skipif(not (DATA.exists() and MODEL.exists()),
                                reason="needs data/fraudTest.csv and model/model.joblib")


@pytest.fixture(scope="module")
def setup():
    bundle = joblib.load(MODEL)
    records = load_records(str(DATA), START, END)
    builder = FeatureBuilder()
    order = [FEATURE_NAMES.index(f) for f in bundle["features"]]
    X = np.asarray([[f[i] for i in order] for f in (builder.transform(from_record(r)) for r in records)],
                   dtype=np.float32)
    offline = dict(zip((r["trans_num"] for r in records), bundle["model"].predict_proba(X)[:, 1]))
    return bundle, records, offline


def reorder_pairs(records, n=20, within=600):
    """Pick up to n transactions that have a later transaction on the same card within
    `within` seconds, and send each one just after that later transaction. Random delays
    rarely reorder a single card's transactions, so this guarantees some do."""
    last, picked, used = {}, {}, set()
    for r in records:
        ts, card, tid = parse_time(r["trans_date_trans_time"]), r["cc_num"], r["trans_num"]
        if card in last and ts - last[card][0] <= within and len(picked) < n:
            earlier = last[card][1]
            if earlier not in used:  # no chains: each transaction is in at most one pair
                picked[earlier] = tid
                used.update((earlier, tid))
        last[card] = (ts, tid)
    return picked  # earlier trans_num -> the later trans_num it is sent after


def stream(bundle, records, reorder=None, batch_size=1, **faults):
    broker = InMemoryBroker()
    if REDIS_URL:
        import redis

        client = redis.Redis.from_url(REDIS_URL)
        client.flushdb()
    else:
        client = fakeredis.FakeRedis()
    store = RedisCardStore(client, prefix="e2e:")
    scorer = Scorer(bundle, store,
                    publish_alert=lambda d: broker.publish("alerts", d),
                    publish_dead_letter=lambda d: broker.publish("dead-letter", d))
    schedule = plan(records, **faults, seed=11)
    if reorder:
        first_send = {}
        for item in schedule:
            if item.kind != "duplicate":
                first_send[json.loads(item.data)["trans_num"]] = item.send_time
        moved = []
        for item in schedule:
            tid = json.loads(item.data)["trans_num"]
            if tid in reorder:
                send = max(first_send[tid], first_send[reorder[tid]] + 0.5)
                if item.kind == "duplicate":  # a copy must not overtake the reordered original
                    item = Scheduled(max(item.send_time, send + 0.5), item.data, "duplicate")
                else:
                    item = Scheduled(send, item.data, "reordered")
            moved.append(item)
        schedule = sorted(moved, key=lambda s: s.send_time)
    for item in schedule:
        broker.publish("transactions", item.data)
    results = []
    if batch_size > 1:
        broker.deliver_batches(
            "transactions",
            lambda batch: results.extend(scorer.handle_batch([(m.data, None) for m in batch])),
            batch_size=batch_size,
        )
    else:
        broker.deliver("transactions", lambda m: results.append(scorer.handle(m.data)))
    alerts = [json.loads(m.data)["trans_num"] for m in broker.drain("alerts")]
    return results, alerts, broker.drain("dead-letter")


def test_stream_matches_offline_scores_exactly_once(setup):
    bundle, records, offline = setup
    results, alerts, dead = stream(bundle, records)
    assert not dead
    assert len(results) == len(records) and not any(r.duplicate for r in results)
    assert {r.trans_num for r in results} == set(offline)
    worst = max(abs(r.score - offline[r.trans_num]) for r in results)
    assert worst < 1e-6
    expected_alerts = {t for t, s in offline.items() if s >= bundle["threshold"]}
    assert set(alerts) == expected_alerts and len(alerts) == len(expected_alerts)
    print(f"\n{len(records)} transactions, {len(alerts)} alerts, max score difference {worst:.2e}")


def test_batched_scoring_matches_offline(setup):
    bundle, records, offline = setup
    results, alerts, _ = stream(bundle, records, batch_size=100)
    assert len(results) == len(records)
    assert max(abs(r.score - offline[r.trans_num]) for r in results) < 1e-6
    assert set(alerts) == {t for t, s in offline.items() if s >= bundle["threshold"]}


def test_duplicates_change_nothing(setup):
    bundle, records, offline = setup
    clean_results, clean_alerts, _ = stream(bundle, records)
    results, alerts, _ = stream(bundle, records, duplicates=0.05)
    dups = [r for r in results if r.duplicate]
    firsts = {r.trans_num: r.score for r in results if not r.duplicate}
    assert dups and len(firsts) == len(records)
    assert all(r.score == firsts[r.trans_num] for r in dups)
    assert firsts == pytest.approx({r.trans_num: r.score for r in clean_results}, abs=0)
    assert sorted(alerts) == sorted(clean_alerts)  # no extra alerts from duplicates
    print(f"\n{len(dups)} duplicate deliveries, alerts identical to the clean run ({len(alerts)})")


def test_late_and_duplicate_events_are_each_scored_once(setup):
    bundle, records, offline = setup
    _, clean_alerts, _ = stream(bundle, records)
    swapped = reorder_pairs(records)
    results, alerts, _ = stream(bundle, records, reorder=swapped, duplicates=0.05, delays=0.05, max_delay=300)
    firsts = [r for r in results if not r.duplicate]
    assert len(firsts) == len(records) == len({r.trans_num for r in firsts})
    late = [r for r in firsts if r.lateness_s > 0]
    assert {r.trans_num for r in late} >= set(swapped)
    assert not any(r.too_late for r in late)  # all within the 10-minute allowance
    changed = sum(abs(r.score - offline[r.trans_num]) > 1e-6 for r in firsts)
    differ = set(alerts) ^ set(clean_alerts)
    # Late arrivals shift a few features (the late transaction is missing from its
    # neighbours' windows when they are scored first), so a few scores move.
    # Each late arrival can change its own score and that of the transaction that
    # overtook it; nothing after both have arrived is affected.
    assert changed <= 2 * len(late)
    assert len(differ) <= max(2, len(clean_alerts) // 20)
    print(f"\n{len(late)} late events; {changed} scores changed; "
          f"{len(differ)} of {len(clean_alerts)} alerts differ from the clean run")
