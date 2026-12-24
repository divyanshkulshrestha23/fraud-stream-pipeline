"""The streaming scorer: one transaction message in, a score (and maybe an alert) out.

For each message:
1. Parse and validate it. A bad message goes to the dead-letter topic with the
   reason, and is acknowledged so it is not redelivered forever.
2. Read and update the card's history in Redis, atomically (pipeline/state.py).
   A redelivered duplicate gets the facts recorded the first time, so it gets
   exactly the same features and score, and the card's history is not changed.
3. Build the features with the same code training used, and score.
4. If the score reaches the alert threshold, publish an alert, unless this
   transaction's alert was already published.
5. Write one JSON log line.

The caller acknowledges the message only after `handle` returns. If anything
raises (Redis down, publish failed), the message is not acknowledged and is
redelivered; step 2 makes that safe. Alerts are therefore at-least-once: in
the rare case of a crash between publishing and recording it, an alert can be
sent twice, with the same transaction ID, so consumers can drop repeats.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from pipeline.features import FEATURE_NAMES, Transaction, from_record, history_features, static_features
from pipeline.state import RedisCardStore

REQUIRED_FIELDS = (
    "trans_num", "cc_num", "trans_date_trans_time", "amt", "category",
    "lat", "long", "merch_lat", "merch_long", "city_pop", "dob",
)
NUMERIC_FIELDS = ("amt", "lat", "long", "merch_lat", "merch_long", "city_pop")


class BadMessage(ValueError):
    """The message can never be processed; it goes to the dead-letter topic."""


def parse_message(data: bytes) -> Transaction:
    try:
        rec = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BadMessage(f"not valid JSON: {exc}") from None
    if not isinstance(rec, dict):
        raise BadMessage("expected a JSON object")
    missing = [f for f in REQUIRED_FIELDS if f not in rec or rec[f] in (None, "")]
    if missing:
        raise BadMessage(f"missing fields: {', '.join(missing)}")
    for name in NUMERIC_FIELDS:
        value = rec[name]
        if isinstance(value, bool):
            raise BadMessage(f"{name} must be a number")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise BadMessage(f"{name} must be a number") from None
        if not math.isfinite(number):
            raise BadMessage(f"{name} must be finite")
    if float(rec["amt"]) < 0:
        raise BadMessage("amt must not be negative")
    try:
        return from_record(rec)
    except (TypeError, ValueError) as exc:
        raise BadMessage(f"invalid value: {exc}") from None


@dataclass(frozen=True)
class Result:
    trans_num: str
    card_last4: str
    event_time: float
    score: float
    alert: bool
    duplicate: bool
    lateness_s: float
    too_late: bool
    alert_published: bool
    latency_ms: float | None  # from publish time to scored, when the publish time is known


class Scorer:
    """Scores transaction messages. Sinks are callables taking (data: bytes)."""

    def __init__(self, bundle: dict, store: RedisCardStore, publish_alert, publish_dead_letter,
                 logger: logging.Logger | None = None, clock=time.time):
        self.model = bundle["model"]
        self.threshold = float(bundle["threshold"])
        self.order = [FEATURE_NAMES.index(f) for f in bundle["features"]]
        self.store = store
        self.publish_alert = publish_alert
        self.publish_dead_letter = publish_dead_letter
        self.log = logger or logging.getLogger("fraud.scorer")
        self.clock = clock

    def features(self, t: Transaction, stats) -> np.ndarray:
        full = static_features(t) + history_features(stats, t)
        return np.asarray([[full[i] for i in self.order]], dtype=np.float32)

    def handle(self, data: bytes, publish_time: float | None = None) -> Result | None:
        try:
            t = parse_message(data)
        except BadMessage as exc:
            self.publish_dead_letter(json.dumps({
                "reason": str(exc),
                "message": data.decode("utf-8", errors="replace")[:2000],
            }).encode())
            self.log.warning(json.dumps({"event": "dead_letter", "reason": str(exc)}))
            return None

        rec = self.store.process(t)
        score = float(self.model.predict_proba(self.features(t, rec.stats))[0, 1])
        alert = score >= self.threshold

        published = False
        if alert and not self.store.was_alerted(t.trans_num):
            self.publish_alert(json.dumps({
                "trans_num": t.trans_num,
                "card_last4": str(t.card)[-4:],
                "event_time": t.ts,
                "score": round(score, 6),
                "threshold": self.threshold,
            }).encode())
            self.store.mark_alerted(t.trans_num)
            published = True

        latency = None if publish_time is None else round((self.clock() - publish_time) * 1000, 2)
        result = Result(
            trans_num=t.trans_num, card_last4=str(t.card)[-4:], event_time=t.ts,
            score=score, alert=alert, duplicate=rec.duplicate, lateness_s=rec.lateness_s,
            too_late=rec.too_late, alert_published=published, latency_ms=latency,
        )
        self.log.info(json.dumps({"event": "scored", **asdict(result)}))
        return result
