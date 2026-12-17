"""Features.

A few things that shaped this:
- Nov-Dec comes after every training date, so the trees don't get month,
  day-of-year or the date. The quarter pattern is handled by the calendar curve in
  model.py; the trees only get day_of_week and market_index for timing.
  (time_index, days_to_quarter_end and day_of_quarter are still built: the curve
  needs days_to_quarter_end and the outlier model uses all three.)
- 8 cities in validation.csv never show up in training (~12% of rows), so I use
  coordinates and distance instead of city/lane IDs.
- quote_signal is left out on purpose. In training it's basically a copy of the
  target (corr +0.997 with $/mile in some months, -0.993 flipped in others, noise
  in August) and in validation it has nothing to do with the rate. See validate.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

GBM_FEATURES = [
    # lane geometry
    "distance",
    "log_distance",
    "great_circle",
    "circuity",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "delta_lat",
    "delta_lon",
    # load
    "equipment",
    "weight",
    "weight_missing",
    # market
    "market_index",
    "market_daily",
    "market_missing",
    # timing (the quarter pattern is in model.CalendarCurve)
    "day_of_week",
]

# Raw time features. Only the outlier model and the "trees only" comparison in
# validate.py give these to the trees.
CALENDAR_TREE_FEATURES = ["time_index", "days_to_quarter_end", "day_of_quarter"]
OUTLIER_FEATURES = GBM_FEATURES + CALENDAR_TREE_FEATURES


def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (
        np.sin((p2 - p1) / 2) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * r * np.arcsin(np.sqrt(a))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_distance"] = np.log(out["distance"])
    out["great_circle"] = haversine_miles(
        out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
    )
    out["circuity"] = out["distance"] / out["great_circle"].clip(lower=1.0)
    out["delta_lat"] = out["delivery_lat"] - out["pickup_lat"]
    out["delta_lon"] = out["delivery_lon"] - out["pickup_lon"]

    out["equipment"] = pd.Categorical(out["equipment"], categories=config.EQUIPMENT_TYPES)

    date = out["date"]
    quarter = date.dt.to_period("Q")
    out["day_of_week"] = date.dt.dayofweek
    out["days_to_quarter_end"] = (quarter.dt.end_time.dt.normalize() - date).dt.days
    out["day_of_quarter"] = (date - quarter.dt.start_time).dt.days
    out["time_index"] = (date - pd.Timestamp("2025-01-01")).dt.days
    return out


def target_log_rpm(df: pd.DataFrame) -> pd.Series:
    """Target is log($/mile). Flatter than the raw rate, and errors become relative."""
    return np.log(df[config.TARGET] / df["distance"])
