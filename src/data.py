"""Loading and cleaning.

What I found and what I did about it:
- negative weight (437 rows in train + validation): these price like the same
  weight without the minus sign, so it's a sign error. Use abs().
- missing weight (~0.6%): fill with the training median for that equipment type
  and keep a weight_missing flag.
- weight capped at 47,500 lb (~2.5%): left alone, rates are flat above ~45k anyway.
- missing market_index (~0.8%): it's one value per day for the whole market (std
  within a day is ~0.025), so fill with that day's median (build_market_calendar).
- bad posted_rate labels (~1.4% of training rows, 2-6x off): see outliers.py.
  Only dropped from training.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config


def load_loads(path) -> pd.DataFrame:
    """Read a load file and parse its date column."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    return df


def build_market_calendar(*frames: pd.DataFrame) -> pd.Series:
    """Median market_index per date.

    Only uses feature columns, so it's fine to include the validation rows here
    (no labels involved).
    """
    stacked = pd.concat([f[["date", "market_index"]] for f in frames], ignore_index=True)
    return stacked.dropna().groupby("date")["market_index"].median().rename("market_daily")


def build_city_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """Lat/lon for each city, taken from the pickup and delivery columns."""
    parts = []
    for f in frames:
        for side in ("pickup", "delivery"):
            p = f[[side, f"{side}_lat", f"{side}_lon"]].copy()
            p.columns = ["city", "lat", "lon"]
            parts.append(p)
    cities = pd.concat(parts, ignore_index=True).drop_duplicates()
    if cities["city"].duplicated().any():
        raise ValueError("a city appears with more than one coordinate pair")
    return cities.set_index("city")


@dataclass
class CleaningStats:
    weight_median_by_equipment: dict
    weight_median: float
    market_median: float

    @classmethod
    def fit(cls, train: pd.DataFrame) -> "CleaningStats":
        w = train["weight"].abs()
        return cls(
            weight_median_by_equipment=w.groupby(train["equipment"]).median().to_dict(),
            weight_median=float(w.median()),
            market_median=float(train["market_index"].median()),
        )


def clean(df: pd.DataFrame, stats: CleaningStats, market_calendar: pd.Series) -> pd.DataFrame:
    """Cleaned copy of a load table (train, validation or the December rows)."""
    out = df.copy()

    unknown = set(out["equipment"].unique()) - set(config.EQUIPMENT_TYPES)
    if unknown:
        raise ValueError(f"unexpected equipment values: {sorted(unknown)}")

    # weight: sign errors and missing values
    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight_missing"] = out["weight"].isna().astype(int)
    fill = out["equipment"].map(stats.weight_median_by_equipment).fillna(stats.weight_median)
    out["weight"] = out["weight"].abs().fillna(fill)

    # market_index: fill with that day's median
    if "market_index" not in out:
        out["market_index"] = np.nan
    out["market_missing"] = out["market_index"].isna().astype(int)
    daily = out["date"].map(market_calendar)
    out["market_index"] = out["market_index"].fillna(daily).fillna(stats.market_median)
    out["market_daily"] = daily.fillna(out["market_index"])
    return out
