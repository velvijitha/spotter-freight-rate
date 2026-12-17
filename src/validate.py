"""Validation on train_test.csv.

The real task is "train on Jan-Oct, predict Nov-Dec", so validation follows time:
1. Expanding-window backtest: 3 folds, each trains on everything before the fold
   start and scores the next two months. Random K-fold isn't the main check
   because it lets the model see neighbouring days and looks better than it is
   (I only run it for comparison).
2. Cold-start test: validation.csv has 8 cities that never appear in training, so
   in the last fold I hide 8 cities from training and score loads that touch them.
3. quote_signal leakage check (quote_signal_check).

Bad labels (outliers.py) are dropped from the training side of every fold. Test
folds are scored on clean rows, and the all-row numbers are saved too.

Run: python -m src.validate
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .baselines import EquipmentMedianRPM, LaneMedianRPM, LinearLogRPM
from .features import CALENDAR_TREE_FEATURES, GBM_FEATURES
from .model import DEFAULT_PARAMS, DEFAULT_ROUNDS, RateModel
from .pipeline import metrics, prepare

ONE_SEED = (config.SEED,)
FINAL = "Calendar curve + LightGBM (final)"
TREES_ONLY = "LightGBM only (time features in trees)"


def fold_split(train: pd.DataFrame, start: str, end: str):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    fit = train[(train["date"] < start) & ~train["is_outlier"]]
    test = train[(train["date"] >= start) & (train["date"] <= end)]
    return fit, test


def score(test: pd.DataFrame, pred: np.ndarray) -> dict:
    clean = ~test["is_outlier"].to_numpy()
    m_clean = metrics(test.loc[clean, config.TARGET], pred[clean])
    m_all = metrics(test[config.TARGET], pred)
    return {**m_clean, "MAE_all_rows": m_all["MAE"], "MAPE_all_rows_%": m_all["MAPE_%"]}


def lgbm(features=None, params=None, rounds=DEFAULT_ROUNDS, seeds=ONE_SEED, use_calendar=True):
    return RateModel(
        features=list(features or GBM_FEATURES),
        params={**DEFAULT_PARAMS, **(params or {})},
        num_boost_round=rounds,
        seeds=seeds,
        use_calendar=use_calendar,
    )


def trees_only():
    """My first version: no calendar curve, time features go straight into the trees."""
    return lgbm(GBM_FEATURES + CALENDAR_TREE_FEATURES, use_calendar=False)


def drop(*names):
    return [f for f in GBM_FEATURES if f not in names]


def model_zoo():
    return {
        "Baseline: equipment median $/mile": lambda: EquipmentMedianRPM(),
        "Baseline: lane+equipment median $/mile": lambda: LaneMedianRPM(),
        "Baseline: ridge on log $/mile": lambda: LinearLogRPM(),
        TREES_ONLY: trees_only,
        FINAL: lambda: lgbm(),
    }


def ablations():
    return {
        FINAL: lambda: lgbm(),
        "+ quote_signal": lambda: lgbm(GBM_FEATURES + ["quote_signal"]),
        "- calendar curve (no quarter cycle / level)": lambda: lgbm(use_calendar=False),
        "- market_index features": lambda: lgbm(drop("market_index", "market_daily", "market_missing")),
        "- weight": lambda: lgbm(drop("weight", "weight_missing")),
        "- coordinates": lambda: lgbm(
            drop("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "delta_lat", "delta_lon",
                 "great_circle", "circuity")
        ),
        "- day_of_week": lambda: lgbm(drop("day_of_week")),
        "num_leaves=63": lambda: lgbm(params={"num_leaves": 63}),
        "min_data_in_leaf=100": lambda: lgbm(params={"min_data_in_leaf": 100}),
        "huber loss": lambda: lgbm(params={"objective": "huber", "alpha": 0.1}),
    }


def run_backtest(train, builders, monthly_out=None):
    rows, monthly = [], []
    for name, build in builders.items():
        for start, end in config.BACKTEST_FOLDS:
            fit, test = fold_split(train, start, end)
            pred = build().fit(fit).predict(test)
            rows.append({"model": name, "fold": f"{start[:7]}..{end[:7]}", **score(test, pred)})
            for month, idx in test.groupby(test["date"].dt.strftime("%Y-%m")).indices.items():
                monthly.append({"model": name, "month": month, **score(test.iloc[idx], pred[idx])})
            print(f"  {name:45s} {start[:7]}  MAE={rows[-1]['MAE']:.2f}  MAPE={rows[-1]['MAPE_%']:.2f}%")
    if monthly_out is not None:
        pd.DataFrame(monthly).to_csv(monthly_out, index=False)
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    cols = ["MAE", "RMSE", "MAPE_%", "MedAPE_%", "MAE_all_rows", "MAPE_all_rows_%"]
    return results.groupby("model", sort=False)[cols].mean().round(3)


def rounds_sweep(train):
    rows = []
    grid = [250, 500, 1000, 1500, 2000, 3000]
    for start, end in config.BACKTEST_FOLDS:
        fit, test = fold_split(train, start, end)
        model = lgbm(rounds=max(grid)).fit(fit)
        for k in grid:
            rows.append({"rounds": k, "fold": start[:7], **score(test, model.predict(test, num_iteration=k))})
    df = pd.DataFrame(rows)
    return df.groupby("rounds")[["MAE", "MAPE_%"]].mean().round(3)


def cold_start_test(train, n_cities=8):
    start, end = config.BACKTEST_FOLDS[-1]
    fit, test = fold_split(train, start, end)
    rng = np.random.default_rng(config.SEED)
    cities = sorted(set(test["pickup"]) | set(test["delivery"]))
    held = set(rng.choice(cities, size=n_cities, replace=False))
    touches = lambda df: df["pickup"].isin(held) | df["delivery"].isin(held)
    fit_cs = fit[~touches(fit)]
    test_new = test[touches(test)]
    test_old = test[~touches(test)]
    out = {"held_out_cities": sorted(held), "rows_scored": int((~test_new["is_outlier"]).sum())}
    for name, build in [
        ("lane+equipment median", LaneMedianRPM),
        ("ridge on log $/mile", LinearLogRPM),
        ("LightGBM", lambda: lgbm()),
    ]:
        model = build().fit(fit_cs)
        out[name] = {
            "unseen-city loads": score(test_new, model.predict(test_new)),
            "seen-city loads": score(test_old, model.predict(test_old)),
        }
        print(f"  cold start {name:25s} unseen MAPE={out[name]['unseen-city loads']['MAPE_%']:.2f}%  "
              f"seen MAPE={out[name]['seen-city loads']['MAPE_%']:.2f}%")
    return out


def random_kfold_comparison(train, n_splits=5):
    """What a random K-fold would report. Only here to compare with the backtest."""
    from sklearn.model_selection import KFold

    clean = train[~train["is_outlier"]]
    rows = []
    for fit_idx, test_idx in KFold(n_splits, shuffle=True, random_state=config.SEED).split(clean):
        fit, test = clean.iloc[fit_idx], clean.iloc[test_idx]
        rows.append(score(test, lgbm().fit(fit).predict(test)))
    out = pd.DataFrame(rows)[["MAE", "MAPE_%"]].mean().round(3).to_dict()
    print(f"  random 5-fold: MAE={out['MAE']:.2f}  MAPE={out['MAPE_%']:.2f}%")
    return out


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def quote_signal_check(train, valid):
    """Can quote_signal be used? (No.)

    1. Each training month: correlation with the true $/mile.
    2. Each validation month: correlation with the *predicted* $/mile from a model
       that doesn't use quote_signal, so no labels are needed. Sanity check: on
       Sep/Oct training data this gives the same answer as the true correlation.
    3. August is the one training month where quote_signal is noise, like Nov-Dec.
       Train on Jan-Jul with and without it and score August.
    """
    clean = train[~train["is_outlier"]]
    rpm = clean[config.TARGET] / clean["distance"]
    train_corr = {
        str(m): round(_corr(g["quote_signal"], rpm[g.index]), 4)
        for m, g in clean.groupby(clean["date"].dt.month)
    }

    detector = lgbm().fit(clean)
    def pred_corr(df):
        pred_rpm = detector.predict(df) / df["distance"]
        return {str(m): round(_corr(g["quote_signal"], pred_rpm[g.index]), 4)
                for m, g in df.groupby(df["date"].dt.month)}
    detector_on_train = pred_corr(clean[clean["date"] >= "2025-09-01"])
    valid_corr = pred_corr(valid)

    fit = clean[clean["date"] < "2025-08-01"]
    test = train[(train["date"] >= "2025-08-01") & (train["date"] <= "2025-08-31")]
    with_qs = score(test, lgbm(GBM_FEATURES + ["quote_signal"]).fit(fit).predict(test))
    without = score(test, lgbm().fit(fit).predict(test))
    out = {
        "train_month_corr_with_true_rpm": train_corr,
        "detector_check_on_train_sep_oct": detector_on_train,
        "validation_month_corr_with_predicted_rpm": valid_corr,
        "august_stress_test": {"with quote_signal": with_qs, "without quote_signal": without},
    }
    print("  train corr by month:", train_corr)
    print("  detector on Sep/Oct:", detector_on_train, " validation:", valid_corr)
    print(f"  August stress test MAPE: with qs {with_qs['MAPE_%']:.2f}%  without {without['MAPE_%']:.2f}%")
    return out


def quarter_end_bias(train):
    """Average log error (%) by equipment over the last 30 days of the June and
    September quarters. Close to zero means the learned ramp is about the right size."""
    out = {}
    for start, end in [config.BACKTEST_FOLDS[0], config.BACKTEST_FOLDS[-1]]:
        fit, test = fold_split(train, start, end)
        test = test[~test["is_outlier"] & (test["days_to_quarter_end"] <= 30)]
        err = np.log(lgbm().fit(fit).predict(test) / test[config.TARGET].to_numpy()) * 100
        month = pd.Timestamp(start).to_period("Q").end_time.strftime("%b")  # the quarter-end month
        out[month] = pd.Series(err, index=test.index).groupby(test["equipment"].astype(str)).mean().round(2).to_dict()
    print("  bias (%) in last 30 days of quarter:", out)
    return out


def plot_backtest_folds(train, path):
    """Daily $/mile, actual vs predicted, for the two folds that include a quarter end."""
    folds = [config.BACKTEST_FOLDS[0], config.BACKTEST_FOLDS[-1]]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), dpi=150)
    for ax, (start, end) in zip(axes, folds):
        fit, test = fold_split(train, start, end)
        test = test[~test["is_outlier"]].copy()
        test["final"] = lgbm().fit(fit).predict(test)
        test["trees"] = trees_only().fit(fit).predict(test)
        daily = test.groupby("date")[[config.TARGET, "final", "trees"]].sum().div(
            test.groupby("date")["distance"].sum(), axis=0)
        ax.plot(daily.index, daily[config.TARGET], color="#1f2937", lw=2.2, label="Actual")
        ax.plot(daily.index, daily["final"], color="#0e7490", lw=1.8, label=FINAL)
        ax.plot(daily.index, daily["trees"], color="#d97706", lw=1.3, ls="--", label=TREES_ONLY)
        last_train = pd.Timestamp(start) - pd.Timedelta(days=1)
        ax.set_title(f"Trained on Jan 1 - {last_train:%b %d}, scored {pd.Timestamp(start):%b}-"
                     f"{pd.Timestamp(end):%b}: daily $/mile", loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel("Rate per mile ($)")
        ax.grid(axis="y", color="#e5e7eb")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    prep = prepare()
    train = prep["train"]
    print(f"training rows: {len(train):,}  flagged mislabeled rates: {int(train['is_outlier'].sum())}")

    print("\n[1] models vs baselines")
    zoo = run_backtest(train, model_zoo(), monthly_out=config.REPORTS_DIR / "backtest_by_month.csv")
    print("\n[2] ablations")
    abl = run_backtest(train, ablations())
    print("\n[3] boosting rounds")
    sweep = rounds_sweep(train)
    print(sweep)
    print("\n[4] cold-start cities")
    cold = cold_start_test(train)
    print("\n[5] quote_signal leakage check")
    qs = quote_signal_check(train, prep["valid"])
    with open(config.REPORTS_DIR / "quote_signal_check.json", "w") as fh:
        json.dump(qs, fh, indent=2)
    print("\n[6] random K-fold (for contrast only)")
    rnd = random_kfold_comparison(train)
    with open(config.REPORTS_DIR / "random_kfold.json", "w") as fh:
        json.dump(rnd, fh, indent=2)
    print("\n[7] quarter-end bias by equipment")
    with open(config.REPORTS_DIR / "quarter_end_bias.json", "w") as fh:
        json.dump(quarter_end_bias(train), fh, indent=2)
    plot_backtest_folds(train, config.FIGURES_DIR / "backtest_folds.png")

    zoo_sum, abl_sum = summarize(zoo), summarize(abl)
    zoo.to_csv(config.REPORTS_DIR / "backtest_by_fold.csv", index=False)
    zoo_sum.to_csv(config.REPORTS_DIR / "backtest_summary.csv")
    abl_sum.to_csv(config.REPORTS_DIR / "ablation_summary.csv")
    sweep.to_csv(config.REPORTS_DIR / "rounds_sweep.csv")
    with open(config.REPORTS_DIR / "cold_start.json", "w") as fh:
        json.dump(cold, fh, indent=2)

    print("\n=== backtest summary (mean of 3 folds, clean test rows) ===")
    print(zoo_sum.to_string())
    print("\n=== ablations ===")
    print(abl_sum.to_string())


if __name__ == "__main__":
    main()
