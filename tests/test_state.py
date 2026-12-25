import random

import fakeredis
import pytest

from pipeline.features import (
    DAY,
    HOUR,
    FeatureBuilder,
    Transaction,
    history_features,
    parse_time,
    static_features,
)
from pipeline.state import ALLOWED_LATENESS, RedisCardStore

T0 = parse_time("2020-03-01 00:00:00")
CATS = ["grocery_pos", "shopping_net", "gas_transport", "travel"]


def txn(n, card=1, ts=T0, amt=10.0, category="grocery_pos"):
    return Transaction(
        trans_num=f"t{n}", card=card, ts=ts, amt=amt, category=category,
        lat=40.0, long=-74.0, merch_lat=40.1, merch_long=-74.1,
        city_pop=1000.0, dob_ts=parse_time("1990-03-01"),
    )


@pytest.fixture
def store():
    return RedisCardStore(fakeredis.FakeRedis(), prefix="test:")


def stream_features(store, t):
    rec = store.process(t)
    return static_features(t) + history_features(rec.stats, t), rec


def random_stream(seed, n=3000, cards=15, days=6):
    """Transactions in time order, with bursts so the 1h and 24h windows are exercised."""
    rng = random.Random(seed)
    times = sorted(T0 + rng.random() * days * DAY for _ in range(n))
    # A few bursts: several transactions on one card within minutes.
    out = []
    for i, ts in enumerate(times):
        card = rng.randrange(cards)
        out.append(txn(i, card=card, ts=ts, amt=round(rng.uniform(1, 500), 2), category=rng.choice(CATS)))
        if rng.random() < 0.03:
            for j in range(rng.randrange(2, 6)):
                out.append(txn(f"{i}b{j}", card=card, ts=ts + 30 * (j + 1),
                               amt=round(rng.uniform(1, 900), 2), category=rng.choice(CATS)))
    out.sort(key=lambda t: t.ts)
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_redis_features_match_in_memory_features(store, seed):
    """The stream must compute exactly what training computed, transaction by transaction."""
    offline = FeatureBuilder()
    for t in random_stream(seed):
        expected = offline.transform(t)
        got, rec = stream_features(store, t)
        assert not rec.duplicate
        assert got == pytest.approx(expected, rel=1e-12, abs=1e-9)


def test_duplicate_returns_first_facts_and_changes_nothing(store):
    store.process(txn(0, ts=T0, amt=10.0))
    first = store.process(txn(1, ts=T0 + 60, amt=20.0))
    again = store.process(txn(1, ts=T0 + 60, amt=20.0))
    assert again.duplicate and not first.duplicate
    assert again.stats == first.stats
    # The duplicate was not counted: the next transaction sees two earlier ones, not three.
    nxt = store.process(txn(2, ts=T0 + 120, amt=5.0))
    assert nxt.stats.count == 2
    assert nxt.stats.txns_1h == 2


def test_late_transaction_lands_in_the_right_window(store):
    store.process(txn(0, ts=T0, amt=10.0))
    store.process(txn(2, ts=T0 + 30 * 60, amt=30.0))
    # Arrives after t2 but happened 5 minutes after t0.
    late = store.process(txn(1, ts=T0 + 5 * 60, amt=20.0))
    assert late.lateness_s == pytest.approx(25 * 60)
    assert late.too_late == (25 * 60 > ALLOWED_LATENESS)
    assert late.stats.txns_1h == 1  # only t0 happened before it
    assert late.stats.prev_ts == pytest.approx(T0)
    # A transaction after all three counts the late one in its window.
    after = store.process(txn(3, ts=T0 + 40 * 60, amt=1.0))
    assert after.stats.txns_1h == 3
    assert after.stats.amt_24h == pytest.approx(60.0)


def test_slightly_late_transaction_is_not_too_late(store):
    store.process(txn(0, ts=T0 + 120))
    late = store.process(txn(1, ts=T0))
    assert late.lateness_s == pytest.approx(120)
    assert not late.too_late


def test_old_history_is_pruned_but_totals_are_kept(store):
    store.process(txn(0, ts=T0, amt=10.0))
    store.process(txn(1, ts=T0 + 3 * DAY, amt=10.0))
    store.process(txn(2, ts=T0 + 3 * DAY + HOUR, amt=10.0))
    members = store.client.zrange("test:card:1:txns", 0, -1)
    assert len(members) == 2  # the 3-day-old one was pruned
    rec = store.process(txn(3, ts=T0 + 3 * DAY + 2 * HOUR))
    assert rec.stats.count == 3  # lifetime count is unaffected by pruning


def test_alert_marking_is_once_only(store):
    assert store.mark_alerted("t9")
    assert not store.mark_alerted("t9")
    assert store.was_alerted("t9") and not store.was_alerted("t8")


def test_process_many_matches_one_at_a_time():
    """A pipelined batch must give exactly what separate calls give, in order,
    including two transactions on one card and a repeat inside the same batch."""
    stream = random_stream(5, n=600, cards=4, days=1)
    stream = stream[:300] + [stream[150]] + stream[300:]  # a duplicate inside a batch
    one = RedisCardStore(fakeredis.FakeRedis(), prefix="one:")
    many = RedisCardStore(fakeredis.FakeRedis(), prefix="many:")
    expected = [one.process(t) for t in stream]
    got = []
    for i in range(0, len(stream), 64):
        got.extend(many.process_many(stream[i:i + 64]))
    assert got == expected
    assert sum(r.duplicate for r in got) == 1
    assert many.process_many([]) == []
