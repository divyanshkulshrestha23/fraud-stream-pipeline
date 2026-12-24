import json
import math

import fakeredis
import numpy as np
import pytest

from pipeline.broker import InMemoryBroker
from pipeline.features import FEATURE_NAMES
from pipeline.scorer import BadMessage, Scorer, parse_message
from pipeline.state import RedisCardStore

RECORD = {
    "trans_num": "abc123", "cc_num": "2291163933867244",
    "trans_date_trans_time": "2020-06-21 12:14:25", "amt": 2.86,
    "category": "personal_care", "lat": 33.9659, "long": -80.9355,
    "merch_lat": 33.986391, "merch_long": -81.200714, "city_pop": 333497.0,
    "dob": "1968-03-19",
}
BURST = FEATURE_NAMES.index("txns_last_1h")


class BurstModel:
    """Fake model: the more earlier transactions in the last hour, the higher the score."""

    def predict_proba(self, X):
        p = 1 - math.exp(-0.7 * float(X[0, BURST]))
        return np.array([[1 - p, p]])


def msg(**changes):
    return json.dumps({**RECORD, **changes}).encode()


class Sinks:
    def __init__(self, fail_first_alert=False):
        self.alerts, self.dead = [], []
        self.fail_first_alert = fail_first_alert

    def alert(self, data):
        if self.fail_first_alert:
            self.fail_first_alert = False
            raise ConnectionError("publish failed")
        self.alerts.append(json.loads(data))

    def dead_letter(self, data):
        self.dead.append(json.loads(data))


def make_scorer(sinks, clock=lambda: 1000.0):
    bundle = {"model": BurstModel(), "features": list(FEATURE_NAMES), "threshold": 0.5}
    store = RedisCardStore(fakeredis.FakeRedis(), prefix="t:")
    return Scorer(bundle, store, sinks.alert, sinks.dead_letter, clock=clock)


@pytest.mark.parametrize("data, reason", [
    (b"not json", "not valid JSON"),
    (b"[1, 2]", "expected a JSON object"),
    (msg(amt=None, category=""), "missing fields: amt, category"),
    (msg(amt=True), "amt must be a number"),
    (msg(amt="ten"), "amt must be a number"),
    (msg(lat="nan"), "lat must be finite"),
    (msg(amt=-1), "amt must not be negative"),
    (msg(trans_date_trans_time="21/06/2020"), "invalid value"),
])
def test_bad_messages_go_to_dead_letter(data, reason):
    sinks = Sinks()
    assert make_scorer(sinks).handle(data) is None
    assert len(sinks.dead) == 1 and reason in sinks.dead[0]["reason"]
    assert not sinks.alerts


def test_parse_message_returns_transaction():
    t = parse_message(msg())
    assert t.trans_num == "abc123" and t.card == 2291163933867244 and t.amt == 2.86
    with pytest.raises(BadMessage):
        parse_message(b"{}")


def burst(n):
    """n transactions on one card, a minute apart."""
    return [msg(trans_num=f"b{i}", trans_date_trans_time=f"2020-06-21 12:{10 + i:02d}:00") for i in range(n)]


def test_burst_raises_an_alert_once_with_masked_card():
    sinks = Sinks()
    scorer = make_scorer(sinks)
    results = [scorer.handle(m) for m in burst(3)]
    assert [r.alert for r in results] == [False, True, True]
    assert [a["trans_num"] for a in sinks.alerts] == ["b1", "b2"]
    assert sinks.alerts[0]["card_last4"] == "7244" and "cc_num" not in sinks.alerts[0]


def test_duplicate_gets_same_score_and_no_second_alert():
    sinks = Sinks()
    scorer = make_scorer(sinks)
    first = [scorer.handle(m) for m in burst(2)]
    again = scorer.handle(burst(2)[1])
    assert again.duplicate and again.score == first[1].score
    assert len(sinks.alerts) == 1 and not again.alert_published
    # The duplicate did not change the card's history.
    third = scorer.handle(msg(trans_num="b9", trans_date_trans_time="2020-06-21 12:12:30"))
    assert third.score == pytest.approx(1 - math.exp(-0.7 * 2))


def test_failed_alert_publish_is_retried_and_sent_exactly_once():
    """Publishing fails, the message is not acknowledged, and redelivery recovers."""
    sinks = Sinks(fail_first_alert=True)
    scorer = make_scorer(sinks)
    broker = InMemoryBroker()
    for m in burst(2):
        broker.publish("transactions", m)
    results = []
    acked = broker.deliver("transactions", lambda message: results.append(scorer.handle(message.data)))
    assert acked == 2
    assert [a["trans_num"] for a in sinks.alerts] == ["b1"]
    retried = [r for r in results if r.trans_num == "b1"]
    assert len(retried) == 1 and retried[0].duplicate and retried[0].alert_published


def test_latency_from_publish_time():
    sinks = Sinks()
    result = make_scorer(sinks, clock=lambda: 1000.25).handle(msg(), publish_time=1000.0)
    assert result.latency_ms == pytest.approx(250.0)


def test_in_memory_broker_gives_up_after_max_attempts():
    broker = InMemoryBroker()
    broker.publish("transactions", b"x")

    def always_fails(message):
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        broker.deliver("transactions", always_fails, max_attempts=3)


class FakePubSubMessage:
    def __init__(self, data):
        self.data, self.attributes, self.delivery_attempt = data, {"publish_time": "1.0"}, None
        self.acked = self.nacked = False

    def ack(self):
        self.acked = True

    def nack(self):
        self.nacked = True


def test_pubsub_callback_acks_only_after_success():
    from pipeline.broker import ack_after

    seen = []
    ok = FakePubSubMessage(b"fine")
    ack_after(lambda m: seen.append(m))(ok)
    assert ok.acked and not ok.nacked and seen[0].data == b"fine" and seen[0].delivery_attempt == 1

    def boom(m):
        raise ConnectionError("redis down")

    bad = FakePubSubMessage(b"x")
    with pytest.raises(ConnectionError):
        ack_after(boom)(bad)
    assert bad.nacked and not bad.acked
