"""Data prep shared by validate, train_predict and eda."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import CleaningStats, build_city_table, build_market_calendar, clean, load_loads
from .features import add_features
from .outliers import outlier_residuals


def prepare():
    """Load, clean and build features for train + validation, and flag bad training labels."""
    train_raw = load_loads(config.TRAIN_PATH)
    valid_raw = load_loads(config.VALIDATION_PATH)

    calendar = build_market_calendar(train_raw, valid_raw)
    cities = build_city_table(train_raw, valid_raw)
    stats = CleaningStats.fit(train_raw)

    train = add_features(clean(train_raw, stats, calendar))
    valid = add_features(clean(valid_raw, stats, calendar))

    train["outlier_residual"] = outlier_residuals(train)
    train["is_outlier"] = train["outlier_residual"].abs() > config.OUTLIER_LOG_THRESHOLD
    return {
        "train_raw": train_raw,
        "valid_raw": valid_raw,
        "train": train,
        "valid": valid,
        "calendar": calendar,
        "cities": cities,
        "stats": stats,
    }


def metrics(actual, predicted) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = predicted - actual
    ape = np.abs(err) / actual
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE_%": float(100 * np.mean(ape)),
        "MedAPE_%": float(100 * np.median(ape)),
        "n": int(len(actual)),
    }
