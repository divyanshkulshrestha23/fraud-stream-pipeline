import numpy as np
import pandas as pd
import pytest

from monitor.run_monitoring import TARGET_ALERT_RATE, daily_metrics, rolling_thresholds


def scored_frame():
    """Ten days of 'train' then five of 'test', 1,000 transactions a day.

    Scores are uniform, so the 99.5th percentile of any window is about 0.995.
    On the test days, the first transaction of each day is fraud with a high score.
    """
    rng = np.random.default_rng(0)
    rows = []
    for day in range(15):
        split = "train" if day < 10 else "test"
        for i in range(1000):
            fraud = split == "test" and i == 0
            rows.append({
                "trans_num": f"{day}-{i}",
                "time": pd.Timestamp("2020-06-01") + pd.Timedelta(days=day, seconds=i * 60),
                "split": split,
                "is_fraud": int(fraud),
                "score": 0.9999 if fraud else rng.random(),
                "batch_ms": 10.0,
            })
    return pd.DataFrame(rows)


def test_rolling_threshold_uses_only_previous_days():
    scored = scored_frame()
    thresholds = rolling_thresholds(scored)
    assert list(thresholds.index) == sorted(scored.loc[scored.split == "test", "time"].dt.normalize().unique())
    first_day = thresholds.index[0]
    window = scored[(scored.time >= first_day - pd.Timedelta(days=7)) & (scored.time < first_day)]
    assert thresholds.iloc[0] == pytest.approx(np.quantile(window.score, 1 - TARGET_ALERT_RATE))


def test_daily_metrics_counts_and_summary():
    scored = scored_frame()
    daily, summary = daily_metrics(scored, fixed=0.999)
    assert len(daily) == 5 and (daily.transactions == 1000).all()
    assert (daily.frauds == 1).all() and (daily.caught_fixed == 1).all()
    assert summary["frauds"] == 5 and summary["fixed_threshold"]["recall"] == 1.0
    # About 0.5% of each day is flagged by the rolling threshold.
    assert summary["rolling_threshold"]["alert_rate"] == pytest.approx(TARGET_ALERT_RATE, abs=0.002)
