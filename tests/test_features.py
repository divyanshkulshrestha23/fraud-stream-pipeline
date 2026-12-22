import math

import pytest

from pipeline.features import (
    CATEGORIES,
    DAY,
    FEATURE_NAMES,
    HISTORY_FEATURES,
    HOUR,
    NO_HISTORY_GAP,
    STATIC_FEATURES,
    FeatureBuilder,
    Transaction,
    from_record,
    haversine_km,
    parse_time,
)

T0 = parse_time("2020-03-01 12:00:00")


def txn(n=0, card=1, ts=T0, amt=10.0, category="grocery_pos"):
    return Transaction(
        trans_num=f"t{n}", card=card, ts=ts, amt=amt, category=category,
        lat=40.0, long=-74.0, merch_lat=40.1, merch_long=-74.1,
        city_pop=1000.0, dob_ts=parse_time("1990-03-01"),
    )


def history(feats):
    return dict(zip(HISTORY_FEATURES, feats[len(STATIC_FEATURES):]))


def test_feature_names_match_vector_length():
    feats = FeatureBuilder().transform(txn())
    assert len(feats) == len(FEATURE_NAMES)
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_first_transaction_has_no_history():
    h = history(FeatureBuilder().transform(txn()))
    assert h["has_history"] == 0.0
    assert h["txns_last_24h"] == 0.0
    assert h["log_secs_since_last"] == pytest.approx(math.log1p(NO_HISTORY_GAP))


def test_history_uses_only_earlier_transactions():
    b = FeatureBuilder()
    b.transform(txn(0, ts=T0, amt=10.0))
    h = history(b.transform(txn(1, ts=T0 + 600, amt=10.0)))
    assert h["has_history"] == 1.0
    assert h["txns_last_1h"] == 1.0  # only the first one, not itself
    assert h["txns_last_24h"] == 1.0
    assert h["log_secs_since_last"] == pytest.approx(math.log1p(600))
    assert h["log_amt_vs_card_mean"] == pytest.approx(0.0)


def test_windows_drop_old_transactions():
    b = FeatureBuilder()
    b.transform(txn(0, ts=T0))
    b.transform(txn(1, ts=T0 + 20 * HOUR))
    h = history(b.transform(txn(2, ts=T0 + 25 * HOUR)))
    assert h["txns_last_24h"] == 1.0  # the 25h-old one has dropped out
    assert h["txns_last_1h"] == 0.0
    assert h["log_card_txn_count"] == pytest.approx(math.log1p(2))  # lifetime count keeps both


def test_cards_are_independent():
    b = FeatureBuilder()
    b.transform(txn(0, card=1))
    h = history(b.transform(txn(1, card=2, ts=T0 + 60)))
    assert h["has_history"] == 0.0


def test_new_category_and_amount_ratio():
    b = FeatureBuilder()
    b.transform(txn(0, amt=9.0, category="grocery_pos"))
    h = history(b.transform(txn(1, ts=T0 + 60, amt=99.0, category="shopping_net")))
    assert h["new_category_for_card"] == 1.0
    assert h["log_amt_vs_card_mean"] == pytest.approx(math.log(100.0 / 10.0))
    h = history(b.transform(txn(2, ts=T0 + 120, category="grocery_pos")))
    assert h["new_category_for_card"] == 0.0


def test_static_features():
    s = dict(zip(STATIC_FEATURES, FeatureBuilder().transform(txn(ts=T0 + 11 * HOUR))))
    assert s["is_night"] == 1.0  # 23:00
    assert s["cat_grocery_pos"] == 1.0
    assert sum(s[f"cat_{c}"] for c in CATEGORIES) == 1.0
    assert s["age_years"] == pytest.approx(30.0, abs=0.01)
    assert s["home_merchant_km"] == pytest.approx(haversine_km(40.0, -74.0, 40.1, -74.1))


def test_haversine_known_distance():
    # One degree of latitude is about 111 km.
    assert haversine_km(0.0, 0.0, 1.0, 0.0) == pytest.approx(111.2, abs=0.1)


def test_from_record_parses_raw_row():
    rec = {
        "trans_num": "abc", "cc_num": "2291163933867244",
        "trans_date_trans_time": "2020-06-21 12:14:25", "amt": "2.86",
        "category": "personal_care", "lat": "33.9659", "long": "-80.9355",
        "merch_lat": "33.986391", "merch_long": "-81.200714",
        "city_pop": "333497", "dob": "1968-03-19",
    }
    t = from_record(rec)
    assert t.card == 2291163933867244
    assert t.ts == parse_time("2020-06-21 12:14:25")
    assert t.ts % DAY == pytest.approx(12 * HOUR + 14 * 60 + 25)


def test_stream_parsing_matches_offline_parsing():
    """The stream builds Transactions from raw records; training uses pandas.
    Both must give the same timestamps, or the model sees different features."""
    import pandas as pd

    from model.train import to_seconds

    times = ["2019-01-01 00:00:18", "2020-06-21 12:14:25", "2020-12-31 23:59:34"]
    offline = to_seconds(pd.Series(times)).tolist()
    assert offline == [parse_time(t) for t in times]
    assert to_seconds(pd.Series(["1968-03-19"])).iloc[0] == parse_time("1968-03-19")
