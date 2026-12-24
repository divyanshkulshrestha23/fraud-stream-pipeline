import csv
import json

import pytest

from pipeline.features import parse_time
from pipeline.replay import FIELDS, load_records, plan, run


def record(i, when):
    return {"trans_num": f"t{i}", "cc_num": "1", "trans_date_trans_time": when, "amt": 1.0,
            "category": "misc_pos", "lat": 0.0, "long": 0.0, "merch_lat": 0.0, "merch_long": 0.0,
            "city_pop": 1.0, "dob": "1990-01-01"}


RECORDS = [record(i, f"2020-07-01 10:{i:02d}:00") for i in range(50)]


def ids(schedule):
    return [json.loads(s.data)["trans_num"] for s in schedule]


def test_plan_without_faults_keeps_order():
    schedule = plan(RECORDS)
    assert ids(schedule) == [r["trans_num"] for r in RECORDS]
    assert {s.kind for s in schedule} == {"normal"}


def test_duplicates_send_every_message_twice():
    schedule = plan(RECORDS, duplicates=1.0)
    assert len(schedule) == 100
    assert sorted(ids(schedule)) == sorted([r["trans_num"] for r in RECORDS] * 2)


def test_delays_move_messages_later_and_plan_is_reproducible():
    schedule = plan(RECORDS, delays=0.3, max_delay=600, seed=4)
    delayed = [s for s in schedule if s.kind == "delayed"]
    assert delayed
    for s in delayed:
        original = parse_time(json.loads(s.data)["trans_date_trans_time"])
        assert original < s.send_time <= original + 600
    assert [s.send_time for s in schedule] == sorted(s.send_time for s in schedule)
    assert plan(RECORDS, delays=0.3, max_delay=600, seed=4) == schedule


def test_run_publishes_everything_and_paces_by_speed():
    schedule = plan(RECORDS)
    sent, waits = [], []
    run(schedule, sent.append, speed=60.0, sleep=waits.append)
    assert len(sent) == 50
    # 49 minutes of event time at 60x is about 49 seconds of waiting by the end.
    assert waits and max(waits) == pytest.approx(49.0, abs=0.5)


def test_load_records_filters_by_day_and_sorts(tmp_path):
    path = tmp_path / "t.csv"
    rows = [record(1, "2020-07-02 00:00:01"), record(2, "2020-07-01 09:00:00"),
            record(3, "2020-07-01 08:00:00"), record(4, "2020-06-30 23:59:59")]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS) + ["is_fraud"])
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "is_fraud": 0})
    got = load_records(str(path), start="2020-07-01", end="2020-07-02")
    assert [r["trans_num"] for r in got] == ["t3", "t2"]
    assert "is_fraud" not in got[0] and got[0]["amt"] == 1.0
