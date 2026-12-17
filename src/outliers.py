"""Find posted_rate values that are clearly wrong.

Fit an L1 LightGBM out-of-fold and flag loads whose log $/mile is more than
config.OUTLIER_LOG_THRESHOLD away from the prediction. L1 so the bad rows don't
pull the prediction toward themselves. I compare against a model rather than a
lane median so lanes with only one or two loads still get a fair check.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from . import config
from .features import OUTLIER_FEATURES, target_log_rpm


def outlier_residuals(df: pd.DataFrame, n_splits: int = 5) -> pd.Series:
    y = target_log_rpm(df).to_numpy()
    oof = np.zeros(len(df))
    params = {
        "objective": "l1",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 40,
        "verbose": -1,
        "seed": config.SEED,
    }
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    for fit_idx, oof_idx in folds.split(df):
        part = df.iloc[fit_idx]
        data = lgb.Dataset(part[OUTLIER_FEATURES], label=y[fit_idx], categorical_feature=["equipment"])
        booster = lgb.train(params, data, num_boost_round=600)
        oof[oof_idx] = booster.predict(df.iloc[oof_idx][OUTLIER_FEATURES])
    return pd.Series(y - oof, index=df.index, name="outlier_residual")


def flag_outliers(df: pd.DataFrame) -> pd.Series:
    resid = outlier_residuals(df)
    return (resid.abs() > config.OUTLIER_LOG_THRESHOLD).rename("is_outlier")
