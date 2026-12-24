"""Feature code shared by offline training and the streaming pipeline.

Each transaction is turned into features in two parts:

- Static features come from the transaction alone (amount, hour, category,
  distance from the cardholder's home to the merchant, and so on).
- History features come from the card's earlier transactions (how many in the
  last hour and day, how this amount compares with the card's usual spend,
  time since the card's last transaction, and so on).

History features are always computed from transactions *before* the current
one, then the current transaction is added to the card's state. Training and
streaming both call `FeatureBuilder.transform`, so a model sees exactly the
same features in both places.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone

HOUR = 3600.0
DAY = 24 * HOUR
# Used for "seconds since last transaction" when a card has no history yet.
NO_HISTORY_GAP = 30 * DAY

CATEGORIES = (
    "entertainment",
    "food_dining",
    "gas_transport",
    "grocery_net",
    "grocery_pos",
    "health_fitness",
    "home",
    "kids_pets",
    "misc_net",
    "misc_pos",
    "personal_care",
    "shopping_net",
    "shopping_pos",
    "travel",
)

STATIC_FEATURES = (
    "log_amt",
    "hour_sin",
    "hour_cos",
    "is_night",
    "age_years",
    "log_city_pop",
    "home_merchant_km",
) + tuple(f"cat_{c}" for c in CATEGORIES)

HISTORY_FEATURES = (
    "has_history",
    "log_card_txn_count",
    "log_secs_since_last",
    "txns_last_1h",
    "txns_last_24h",
    "log_amt_sum_24h",
    "log_amt_vs_card_mean",
    "new_category_for_card",
)

FEATURE_NAMES = STATIC_FEATURES + HISTORY_FEATURES


@dataclass(frozen=True)
class Transaction:
    """The fields the features need, already parsed."""

    trans_num: str
    card: int
    ts: float  # seconds since the epoch
    amt: float
    category: str
    lat: float
    long: float
    merch_lat: float
    merch_long: float
    city_pop: float
    dob_ts: float  # cardholder's date of birth, seconds since the epoch


def parse_time(text: str) -> float:
    """Parse '2019-01-01 00:00:18' or '1968-03-19' as UTC seconds."""
    fmt = "%Y-%m-%d %H:%M:%S" if " " in text else "%Y-%m-%d"
    return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).timestamp()


def from_record(rec: dict) -> Transaction:
    """Build a Transaction from a raw dataset row or a stream message."""
    return Transaction(
        trans_num=str(rec["trans_num"]),
        card=int(rec["cc_num"]),
        ts=parse_time(str(rec["trans_date_trans_time"])),
        amt=float(rec["amt"]),
        category=str(rec["category"]),
        lat=float(rec["lat"]),
        long=float(rec["long"]),
        merch_lat=float(rec["merch_lat"]),
        merch_long=float(rec["merch_long"]),
        city_pop=float(rec["city_pop"]),
        dob_ts=parse_time(str(rec["dob"])),
    )


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def static_features(t: Transaction) -> list[float]:
    seconds_of_day = t.ts % DAY
    hour = int(seconds_of_day // HOUR)
    angle = 2 * math.pi * seconds_of_day / DAY
    feats = [
        math.log1p(t.amt),
        math.sin(angle),
        math.cos(angle),
        1.0 if hour >= 22 or hour <= 3 else 0.0,
        (t.ts - t.dob_ts) / (365.25 * DAY),
        math.log1p(t.city_pop),
        haversine_km(t.lat, t.long, t.merch_lat, t.merch_long),
    ]
    feats.extend(1.0 if t.category == c else 0.0 for c in CATEGORIES)
    return feats


@dataclass(frozen=True)
class HistoryStats:
    """Raw facts about a card's earlier transactions, before any transformation.

    Both the in-memory CardState and the Redis store (pipeline/state.py) produce
    these, and `history_features` turns them into features, so the two can only
    differ if the raw facts differ.
    """

    count: int  # earlier transactions on the card
    amt_total: float  # their total amount
    prev_ts: float | None  # time of the latest earlier transaction
    txns_1h: int  # earlier transactions in the hour up to this one
    txns_24h: int  # earlier transactions in the day up to this one
    amt_24h: float  # their total amount in that day
    category_seen: bool  # has the card used this category before


def history_features(stats: HistoryStats, t: Transaction) -> list[float]:
    if stats.count == 0:
        return [0.0, 0.0, math.log1p(NO_HISTORY_GAP), 0.0, 0.0, 0.0, 0.0, 0.0]
    mean_amt = stats.amt_total / stats.count
    gap = max(t.ts - stats.prev_ts, 0.0) if stats.prev_ts is not None else NO_HISTORY_GAP
    return [
        1.0,
        math.log1p(stats.count),
        math.log1p(gap),
        float(stats.txns_1h),
        float(stats.txns_24h),
        math.log1p(stats.amt_24h),
        math.log((t.amt + 1.0) / (mean_amt + 1.0)),
        0.0 if stats.category_seen else 1.0,
    ]


class CardState:
    """What we remember about one card: its last day of transactions and totals.

    Assumes transactions arrive in time order (true when training offline).
    The streaming store in pipeline/state.py also handles late arrivals.
    """

    __slots__ = ("recent", "count", "amt_total", "last_ts", "categories")

    def __init__(self) -> None:
        self.recent: deque[tuple[float, float]] = deque()  # (ts, amt) within the last 24h
        self.count = 0
        self.amt_total = 0.0
        self.last_ts: float | None = None
        self.categories: set[str] = set()

    def stats(self, t: Transaction) -> HistoryStats:
        """Facts about the card's transactions before `t`."""
        # Drop transactions older than 24h before this one.
        while self.recent and self.recent[0][0] < t.ts - DAY:
            self.recent.popleft()
        last_1h = 0
        for ts, _ in reversed(self.recent):
            if ts < t.ts - HOUR:
                break
            last_1h += 1
        return HistoryStats(
            count=self.count,
            amt_total=self.amt_total,
            prev_ts=self.last_ts,
            txns_1h=last_1h,
            txns_24h=len(self.recent),
            amt_24h=sum(a for _, a in self.recent),
            category_seen=t.category in self.categories,
        )

    def features(self, t: Transaction) -> list[float]:
        """History features for `t`, using only transactions before it."""
        return history_features(self.stats(t), t)

    def add(self, t: Transaction) -> None:
        self.recent.append((t.ts, t.amt))
        self.count += 1
        self.amt_total += t.amt
        self.last_ts = t.ts if self.last_ts is None else max(self.last_ts, t.ts)
        self.categories.add(t.category)


class FeatureBuilder:
    """Turns transactions, in time order, into feature vectors.

    `transform` computes the features for a transaction and then records it in
    the card's state, so call it once per transaction, in time order.
    """

    def __init__(self) -> None:
        self.cards: dict[int, CardState] = {}

    def transform(self, t: Transaction) -> list[float]:
        state = self.cards.get(t.card)
        if state is None:
            state = self.cards[t.card] = CardState()
        feats = static_features(t) + state.features(t)
        state.add(t)
        return feats
