"""Simple baselines to compare the real model against."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from . import config


def _rpm(df):
    return df[config.TARGET] / df["distance"]


class EquipmentMedianRPM:
    """Median $/mile for the equipment type, times distance."""

    def fit(self, df):
        self.rpm_ = _rpm(df).groupby(df["equipment"], observed=True).median()
        return self

    def predict(self, df):
        return df["equipment"].map(self.rpm_).astype(float).to_numpy() * df["distance"].to_numpy()


class LaneMedianRPM:
    """Lookup: median $/mile for the same lane and equipment.

    If that lane/equipment combo is missing, use the lane median scaled by the
    equipment premium, and for brand new lanes just the equipment median.
    """

    def fit(self, df):
        rpm = _rpm(df)
        lane = df["pickup"] + ">" + df["delivery"]
        self.lane_eq_ = rpm.groupby([lane, df["equipment"].astype(str)]).median()
        self.lane_ = rpm.groupby(lane).median()
        eq = rpm.groupby(df["equipment"].astype(str)).median()
        self.eq_ = eq
        self.eq_ratio_ = eq / rpm.median()
        return self

    def predict(self, df):
        lane = df["pickup"] + ">" + df["delivery"]
        eq = df["equipment"].astype(str)
        key = pd.MultiIndex.from_arrays([lane, eq])
        rpm = pd.Series(self.lane_eq_.reindex(key).to_numpy(), index=df.index)
        fallback_lane = lane.map(self.lane_) * eq.map(self.eq_ratio_)
        rpm = rpm.fillna(fallback_lane).fillna(eq.map(self.eq_))
        return rpm.to_numpy() * df["distance"].to_numpy()


class LinearLogRPM:
    """Ridge regression on log $/mile with a few hand-made features."""

    def _design(self, df):
        x = pd.DataFrame(index=df.index)
        x["log_d"] = df["log_distance"]
        x["log_d2"] = df["log_distance"] ** 2
        for e in config.EQUIPMENT_TYPES[1:]:
            x[f"eq_{e}"] = (df["equipment"] == e).astype(float)
        x["weight"] = df["weight"] / 1e4
        x["market"] = df["market_index"]
        for d in range(1, 7):
            x[f"dow_{d}"] = (df["day_of_week"] == d).astype(float)
        x["qe_ramp"] = np.clip(35 - df["days_to_quarter_end"], 0, None) / 35
        for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
            x[c] = df[c] / 10
        return x

    def fit(self, df):
        self.model_ = Ridge(alpha=1.0).fit(self._design(df), np.log(_rpm(df)))
        return self

    def predict(self, df):
        return np.exp(self.model_.predict(self._design(df))) * df["distance"].to_numpy()
