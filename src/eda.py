"""EDA: data-quality counts and the figures for the report.

Run:  python -m src.eda
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .pipeline import prepare

INK = "#1f2937"
TEAL = "#0e7490"
AMBER = "#d97706"
RED = "#b91c1c"
GRID = "#e5e7eb"


def _style(ax, title, ylabel=None, xlabel=None):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def data_quality(prep) -> dict:
    tr, va = prep["train_raw"], prep["valid_raw"]
    train = prep["train"]
    new_cities = sorted((set(va.pickup) | set(va.delivery)) - (set(tr.pickup) | set(tr.delivery)))
    touches_new = va.pickup.isin(new_cities) | va.delivery.isin(new_cities)
    resid = train["outlier_residual"]
    return {
        "train_rows": len(tr),
        "validation_rows": len(va),
        "train_dates": [str(tr.date.min().date()), str(tr.date.max().date())],
        "validation_dates": [str(va.date.min().date()), str(va.date.max().date())],
        "duplicate_load_ids": int(tr.load_id.duplicated().sum() + va.load_id.duplicated().sum()),
        "negative_weight": {"train": int((tr.weight < 0).sum()), "validation": int((va.weight < 0).sum())},
        "missing_weight": {"train": int(tr.weight.isna().sum()), "validation": int(va.weight.isna().sum())},
        "weight_at_cap_47500": {"train": int((tr.weight.abs() == 47500).sum()),
                                "validation": int((va.weight.abs() == 47500).sum())},
        "missing_market_index": {"train": int(tr.market_index.isna().sum()),
                                 "validation": int(va.market_index.isna().sum())},
        "mislabeled_rates": {
            "total": int(train.is_outlier.sum()),
            "too_low": int((resid < -config.OUTLIER_LOG_THRESHOLD).sum()),
            "too_high": int((resid > config.OUTLIER_LOG_THRESHOLD).sum()),
            "share_%": round(100 * float(train.is_outlier.mean()), 2),
        },
        "clean_residual_std_log": round(float(resid[~train.is_outlier].std()), 4),
        "new_cities_in_validation": new_cities,
        "validation_rows_touching_new_city": int(touches_new.sum()),
        "market_index_within_day_std": round(float(tr.groupby("date").market_index.std().mean()), 4),
    }


def residual_frame(train: pd.DataFrame) -> pd.DataFrame:
    """log $/mile with the lane x equipment average, weight and market_index taken out (for plots)."""
    c = train[~train.is_outlier].copy()
    lr = np.log(c[config.TARGET] / c["distance"])
    c["r_lane"] = lr - lr.groupby([c.pickup, c.delivery, c.equipment.astype(str)]).transform("mean")
    X = np.column_stack([np.ones(len(c)), c.weight / 1e4])
    b, *_ = np.linalg.lstsq(X, c.r_lane, rcond=None)
    c["r_weight"] = c.r_lane - X[:, 1] * b[1]
    X = np.column_stack([np.ones(len(c)), c.market_index])
    b2, *_ = np.linalg.lstsq(X, c.r_weight, rcond=None)
    c["r_market"] = c.r_weight - X @ b2
    c["market_slope"] = b2[1]
    return c


def fig_outliers(train, path):
    r = train["outlier_residual"].clip(-2.5, 2.5)
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    bins = np.linspace(-2.5, 2.5, 101)
    ax.hist(r[~train.is_outlier], bins=bins, color=TEAL, label="kept")
    ax.hist(r[train.is_outlier], bins=bins, color=RED, label="flagged as mislabeled")
    ax.set_yscale("log")
    for t in (-config.OUTLIER_LOG_THRESHOLD, config.OUTLIER_LOG_THRESHOLD):
        ax.axvline(t, color=INK, lw=0.8, ls="--")
    _style(ax, "posted_rate vs. out-of-fold expectation", "loads (log scale)",
           r"log(actual \$/mile) $-$ log(expected \$/mile)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_market(prep, path):
    tr = prep["train_raw"].groupby("date").market_index.mean()
    va = prep["valid_raw"].groupby("date").market_index.mean()
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=150)
    ax.plot(tr.index, tr.values, color=TEAL, lw=1, label="train_test.csv")
    ax.plot(va.index, va.values, color=AMBER, lw=1, label="validation.csv (features only)")
    _style(ax, "Daily mean market_index: weekly cycle (Thu high, Sun/Mon low) plus regime shifts",
           "market_index")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_quarter_ramp(c, path):
    daily = c.groupby("date")[["r_weight", "r_market"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=150)
    ax = axes[0]
    ax.plot(daily.index, daily.r_market, color=INK, lw=1)
    for q in ["2025-04-01", "2025-07-01", "2025-10-01"]:
        ax.axvline(pd.Timestamp(q), color=RED, lw=0.8, ls=":")
    _style(ax, "Rate residual after lane, weight, market_index", "log $/mile residual")
    ax.tick_params(axis="x", rotation=30)
    ax = axes[1]
    dt = (c.date.dt.to_period("Q").dt.end_time.dt.normalize() - c.date).dt.days
    sub = c[c.date < "2025-10-01"].assign(dtqe=dt)
    for eq, color in zip(config.EQUIPMENT_TYPES, [TEAL, AMBER, RED]):
        g = sub[sub.equipment == eq].groupby("dtqe").r_market.mean()
        g = g - g[g.index.to_series().between(45, 75)].mean()
        ax.plot(g.index, g.rolling(5, center=True, min_periods=1).mean() * 100, color=color, label=eq)
    ax.invert_xaxis()
    _style(ax, "Quarter-end ramp (Q1-Q3 pooled)", "% vs. mid-quarter", "days to quarter end")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_weight(c, path):
    bins = [0, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 47499, 47501]
    labels = ["<10k", "10-15k", "15-20k", "20-25k", "25-30k", "30-35k", "35-40k", "40-45k", "45-47.5k", "=47.5k cap"]
    g = c.groupby(pd.cut(c.weight, bins, labels=labels), observed=True).r_lane.mean() * 100
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    ax.bar(g.index.astype(str), g.values, color=TEAL)
    _style(ax, "Weight effect on $/mile (vs. lane + equipment average)", "% difference")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    prep = prepare()
    dq = data_quality(prep)
    c = residual_frame(prep["train"])
    dq["market_index_elasticity_log_per_unit"] = round(float(c.market_slope.iloc[0]), 4)
    with open(config.REPORTS_DIR / "data_quality.json", "w") as fh:
        json.dump(dq, fh, indent=2)
    print(json.dumps(dq, indent=2))
    fig_outliers(prep["train"], config.FIGURES_DIR / "outliers.png")
    fig_market(prep, config.FIGURES_DIR / "market_index.png")
    fig_quarter_ramp(c, config.FIGURES_DIR / "quarter_ramp.png")
    fig_weight(c, config.FIGURES_DIR / "weight_effect.png")
    print("figures written to", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
