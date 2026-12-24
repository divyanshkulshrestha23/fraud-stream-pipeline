"""Train the fraud model offline and measure what history features add.

Reads data/fraudTrain.csv and data/fraudTest.csv, replays every transaction
in time order through the same FeatureBuilder the stream uses, then trains
two model types, each with and without the history features.

Splits (by time, never shuffled):
- fit: fraudTrain.csv up to VALIDATION_START
- validation: fraudTrain.csv from VALIDATION_START (used to pick the model)
- test: fraudTest.csv (reported, never used for choices)

Usage: python model/train.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.features import (  # noqa: E402
    FEATURE_NAMES,
    HISTORY_FEATURES,
    STATIC_FEATURES,
    FeatureBuilder,
    Transaction,
    parse_time,
)

DATA = ROOT / "data"
MODEL_DIR = ROOT / "model"
VALIDATION_START = "2020-01-01 00:00:00"
ALERT_RATES = (0.005, 0.01, 0.02)
DEFAULT_ALERT_RATE = 0.005  # the served threshold flags about this share of transactions
SEED = 0

COLUMNS = [
    "trans_date_trans_time", "cc_num", "category", "amt", "lat", "long",
    "merch_lat", "merch_long", "city_pop", "dob", "trans_num", "is_fraud",
]


def load() -> pd.DataFrame:
    parts = []
    for name, split in (("fraudTrain.csv", "train"), ("fraudTest.csv", "test")):
        df = pd.read_csv(DATA / name, usecols=COLUMNS)
        df["split"] = split
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["ts"] = to_seconds(df["trans_date_trans_time"])
    df["dob_ts"] = to_seconds(df["dob"])
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def to_seconds(col: pd.Series) -> pd.Series:
    """Seconds since the epoch, whatever unit pandas stores datetimes in."""
    return (pd.to_datetime(col) - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)


def cached_features(df: pd.DataFrame) -> np.ndarray:
    """Build features, reusing data/features-<hash>.npy if features.py is unchanged."""
    code = (ROOT / "pipeline" / "features.py").read_bytes()
    path = DATA / f"features-{hashlib.sha256(code).hexdigest()[:12]}.npy"
    if path.exists():
        X = np.load(path)
        if len(X) == len(df):
            print(f"reused cached features from {path.name}")
            return X
    t0 = time.time()
    X = build_features(df)
    np.save(path, X)
    print(f"built features in {time.time() - t0:.0f}s")
    return X


def build_features(df: pd.DataFrame) -> np.ndarray:
    builder = FeatureBuilder()
    out = np.empty((len(df), len(FEATURE_NAMES)), dtype=np.float32)
    cols = zip(
        df["trans_num"], df["cc_num"], df["ts"], df["amt"], df["category"],
        df["lat"], df["long"], df["merch_lat"], df["merch_long"],
        df["city_pop"], df["dob_ts"],
    )
    for i, row in enumerate(cols):
        t = Transaction(row[0], int(row[1]), float(row[2]), float(row[3]), row[4],
                        float(row[5]), float(row[6]), float(row[7]), float(row[8]),
                        float(row[9]), float(row[10]))
        out[i] = builder.transform(t)
    return out


def alert_stats(y: np.ndarray, scores: np.ndarray) -> dict:
    """Precision and recall if we alert on the top `rate` share of transactions."""
    order = np.argsort(-scores, kind="stable")
    stats = {}
    for rate in ALERT_RATES:
        k = max(1, int(round(rate * len(y))))
        hits = int(y[order[:k]].sum())
        stats[f"{rate:.1%}"] = {
            "precision": round(hits / k, 4),
            "recall": round(hits / max(int(y.sum()), 1), 4),
        }
    return stats


def evaluate(y: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "pr_auc": round(float(average_precision_score(y, scores)), 4),
        "alert_rates": alert_stats(y, scores),
    }


# Candidate settings per model type. Each is fitted on the fit split and the one
# with the best validation PR-AUC is kept; the test split plays no part.
# The first gradient boosting run used learning_rate=0.1 and scored far lower
# (validation PR-AUC about 0.61), so the learning rate is part of the search.
CANDIDATES = {
    "logistic_regression": [
        {},
    ],
    "gradient_boosting": [
        {"learning_rate": 0.1},
        {"learning_rate": 0.05, "min_samples_leaf": 200, "l2_regularization": 1.0},
        {"learning_rate": 0.05, "class_weight": "balanced"},
    ],
}


def make_model(kind: str, params: dict):
    if kind == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, **params),
        )
    return HistGradientBoostingClassifier(
        max_iter=300, early_stopping=False, random_state=SEED, **params
    )


def main() -> None:
    started = time.time()
    df = load()
    print(f"loaded {len(df):,} transactions in {time.time() - started:.0f}s")

    X = cached_features(df)

    y = df["is_fraud"].to_numpy()
    val_start = parse_time(VALIDATION_START)
    is_test = (df["split"] == "test").to_numpy()
    is_val = ~is_test & (df["ts"].to_numpy() >= val_start)
    is_fit = ~is_test & ~is_val

    feature_sets = {
        "static_only": [FEATURE_NAMES.index(f) for f in STATIC_FEATURES],
        "static_plus_history": [FEATURE_NAMES.index(f) for f in FEATURE_NAMES],
    }

    results = {}
    fitted = {}
    X_fit, y_fit, X_val, y_val = X[is_fit], y[is_fit], X[is_val], y[is_val]
    for kind, candidates in CANDIDATES.items():
        for set_name, idx in feature_sets.items():
            best_val, best = -1.0, None
            tried = []
            for params in candidates:
                t0 = time.time()
                model = make_model(kind, params).fit(X_fit[:, idx], y_fit)
                val_scores = model.predict_proba(X_val[:, idx])[:, 1]
                val_ap = float(average_precision_score(y_val, val_scores))
                tried.append({"params": params, "validation_pr_auc": round(val_ap, 4)})
                print(f"{kind}/{set_name} {params}: validation PR-AUC {val_ap:.4f} "
                      f"({time.time() - t0:.0f}s)")
                if val_ap > best_val:
                    best_val, best = val_ap, (model, params, val_scores)
            model, params, val_scores = best
            key = f"{kind}/{set_name}"
            results[key] = {
                "params": params,
                "settings_tried": tried,
                "validation": evaluate(y_val, val_scores),
                "test": evaluate(y[is_test], model.predict_proba(X[is_test][:, idx])[:, 1]),
            }
            fitted[key] = (model, set_name, val_scores)
            print(f"  -> {key}: kept {params}, test PR-AUC {results[key]['test']['pr_auc']}")

    best = max(results, key=lambda k: results[k]["validation"]["pr_auc"])
    model, set_name, val_scores = fitted[best]
    # The alert threshold is set on validation scores, never on the test split:
    # the score above which the riskiest DEFAULT_ALERT_RATE of validation falls.
    threshold = float(np.quantile(val_scores, 1 - DEFAULT_ALERT_RATE))
    idx = feature_sets[set_name]
    test_flagged = model.predict_proba(X[is_test][:, idx])[:, 1] >= threshold
    y_test = y[is_test]
    threshold_on_test = {
        "alert_rate": round(float(test_flagged.mean()), 5),
        "precision": round(float(y_test[test_flagged].mean()), 4) if test_flagged.any() else 0.0,
        "recall": round(float(test_flagged[y_test == 1].mean()), 4),
    }
    joblib.dump(
        {
            "model": model,
            "features": [FEATURE_NAMES[i] for i in idx],
            "threshold": threshold,
            "alert_rate": DEFAULT_ALERT_RATE,
        },
        MODEL_DIR / "model.joblib",
    )

    metrics = {
        "chosen_model": best,
        "chosen_by": "highest validation PR-AUC",
        "alert_threshold": {
            "value": threshold,
            "target_alert_rate": DEFAULT_ALERT_RATE,
            "set_on": "validation scores",
            "on_test": threshold_on_test,
        },
        "splits": {
            name: {
                "rows": int(mask.sum()),
                "frauds": int(y[mask].sum()),
                "fraud_rate": round(float(y[mask].mean()), 5),
                "from": str(df.loc[mask, "trans_date_trans_time"].min()),
                "to": str(df.loc[mask, "trans_date_trans_time"].max()),
            }
            for name, mask in (("fit", is_fit), ("validation", is_val), ("test", is_test))
        },
        "results": results,
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"chosen: {best}; wrote model/model.joblib and model/metrics.json "
          f"({time.time() - started:.0f}s total)")


if __name__ == "__main__":
    main()
