"""The rate model: a calendar curve plus LightGBM, both on log($/mile).

    log($/mile) = calendar(date, equipment) + gbm(lane, load, market, day of week)
    rate        = exp(log $/mile) * distance

Why the calendar part: rates ramp up over the last month or so of every quarter,
drop on the 1st, and the level steps up each quarter. My first version just gave
the trees time_index / days_to_quarter_end. It backtested fine (1.90% MAPE) but
the December prediction only climbed ~1% over the month. The trees were learning
"late March is expensive", "late June is expensive" instead of "quarter end is
expensive", and those dates never come back. So I pulled the calendar out into a
small linear model with one ramp shape per equipment type, shared by all quarters.
That got the backtest to 1.71% and the December climb to ~3%.

    calendar = level[quarter] + sum_h beta[equip, h] * max(0, h - days_to_quarter_end) / h

for h in HINGES. A quarter that isn't in the training data uses the last level we
have, so Nov-Dec use Q4's level (estimated from October).

Fitting goes back and forth between the two parts:
  1. rough calendar from a regression on lane x equipment de-meaned data
  2. gbm with the calendar as a fixed offset (init_score)
  3. refit the calendar on y - gbm
  4. refit the gbm with the new offset
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .features import GBM_FEATURES, target_log_rpm

DEFAULT_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
}
DEFAULT_ROUNDS = 1500
HINGES = (3, 7, 14, 21, 28, 35, 45)


class CalendarCurve:
    """Quarter level + quarter-end ramp per equipment type. It's linear, so lstsq is enough."""

    def _quarters(self, df):
        """Quarter of each row. A quarter we haven't seen maps to the latest one before it."""
        q = df["date"].dt.to_period("Q")
        seen = self.quarters_

        def snap(p):
            earlier = [s for s in seen if s <= p]
            return earlier[-1] if earlier else seen[0]

        return q.map({p: snap(p) for p in q.unique()})

    def design(self, df) -> pd.DataFrame:
        q = self._quarters(df)
        cols = {f"level_{p}": (q == p).astype(float) for p in self.quarters_}
        dtqe = df["days_to_quarter_end"].to_numpy()
        equip = df["equipment"].astype(str).to_numpy()
        for e in config.EQUIPMENT_TYPES:
            is_e = (equip == e).astype(float)
            for h in HINGES:
                cols[f"ramp_{e}_{h}"] = is_e * np.clip(h - dtqe, 0, None) / h
        return pd.DataFrame(cols, index=df.index)

    def init_fit(self, df, y) -> "CalendarCurve":
        """Starting estimate. De-meaning by lane x equipment removes most of the lane
        effect, so the quarter pattern shows up without the trees."""
        self.quarters_ = sorted(df["date"].dt.to_period("Q").unique())
        groups = [df["pickup"], df["delivery"], df["equipment"].astype(str)]
        X = self.design(df)
        controls = pd.DataFrame({"weight": df["weight"] / 1e4, "market": df["market_index"]})
        full = pd.concat([X, controls], axis=1)
        full_dm = full - full.groupby(groups).transform("mean")
        y_dm = y - pd.Series(y, index=df.index).groupby(groups).transform("mean").to_numpy()
        beta, *_ = np.linalg.lstsq(full_dm.to_numpy(), y_dm, rcond=None)
        # levels are only relative to each other here, the gbm picks up the constant
        self.coef_ = pd.Series(beta[: X.shape[1]], index=X.columns)
        return self

    def fit(self, df, target) -> "CalendarCurve":
        X = self.design(df)
        beta, *_ = np.linalg.lstsq(X.to_numpy(), target, rcond=None)
        self.coef_ = pd.Series(beta, index=X.columns)
        return self

    def predict(self, df) -> np.ndarray:
        return self.design(df).to_numpy() @ self.coef_.to_numpy()

    def ramp_curve(self, days=range(0, 61)) -> pd.DataFrame:
        """Ramp (in log points) for each equipment type by days to quarter end, for plotting."""
        out = {}
        for e in config.EQUIPMENT_TYPES:
            out[e] = [
                sum(self.coef_[f"ramp_{e}_{h}"] * max(0, h - d) / h for h in HINGES) for d in days
            ]
        return pd.DataFrame(out, index=list(days))


@dataclass
class RateModel:
    features: list = field(default_factory=lambda: list(GBM_FEATURES))
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    num_boost_round: int = DEFAULT_ROUNDS
    seeds: tuple = (config.SEED, config.SEED + 1, config.SEED + 2)
    use_calendar: bool = True

    def _fit_gbm(self, df, y, offset):
        self.boosters = []
        for seed in self.seeds:
            data = lgb.Dataset(df[self.features], label=y, init_score=offset,
                               categorical_feature=["equipment"])
            self.boosters.append(
                lgb.train({**self.params, "seed": seed}, data, num_boost_round=self.num_boost_round)
            )

    def _gbm(self, df, num_iteration=None):
        return np.mean(
            [b.predict(df[self.features], num_iteration=num_iteration) for b in self.boosters], axis=0
        )

    def fit(self, df: pd.DataFrame) -> "RateModel":
        y = target_log_rpm(df).to_numpy()
        if not self.use_calendar:
            self.calendar = None
            self._fit_gbm(df, y, np.zeros(len(df)))
            return self
        self.calendar = CalendarCurve().init_fit(df, y)
        self._fit_gbm(df, y, self.calendar.predict(df))
        self.calendar.fit(df, y - self._gbm(df))
        self._fit_gbm(df, y, self.calendar.predict(df))
        return self

    def predict_log_rpm(self, df: pd.DataFrame, num_iteration: int | None = None) -> np.ndarray:
        offset = self.calendar.predict(df) if self.calendar is not None else 0.0
        return self._gbm(df, num_iteration) + offset

    def predict(self, df: pd.DataFrame, num_iteration: int | None = None) -> np.ndarray:
        return np.exp(self.predict_log_rpm(df, num_iteration)) * df["distance"].to_numpy()

    def feature_importance(self) -> pd.Series:
        gain = np.mean([b.feature_importance("gain") for b in self.boosters], axis=0)
        return pd.Series(gain, index=self.features).sort_values(ascending=False)
