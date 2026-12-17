"""Train the final model on all clean labeled loads and write the output files.

Writes:
  validation_predictions.csv       load_id,predicted_rate for the 12,000 validation loads
  data/december_chart_inputs.csv   the 31 December rows with predicted_rate filled in
  artifacts/                       boosters, feature importance, December breakdown

Run: python -m src.train_predict
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import clean
from .features import add_features
from .model import RateModel
from .pipeline import prepare


def december_frame(raw: pd.DataFrame, cities: pd.DataFrame) -> pd.DataFrame:
    """Turn the chart input into rows the model can score.

    The chart rows have no market_index, so clean() fills it with that day's median
    from validation.csv (it has December loads on every date). quote_signal isn't
    used by the model, so it isn't needed here.
    """
    df = raw[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df["distance"] = df["distance"].astype(float)
    df["weight"] = df["weight"].astype(float)
    for side in ("pickup", "delivery"):
        missing = set(df[side]) - set(cities.index)
        if missing:
            raise ValueError(f"no coordinates for {side} cities {missing}")
        df[f"{side}_lat"] = df[side].map(cities["lat"])
        df[f"{side}_lon"] = df[side].map(cities["lon"])
    df["market_index"] = np.nan
    return df


def write_validation_predictions(valid: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    template = pd.read_csv(config.TEMPLATE_PATH)
    by_id = pd.Series(pred, index=valid["load_id"].to_numpy())
    if by_id.index.duplicated().any():
        raise ValueError("duplicate load_id in validation.csv")
    filled = template[["load_id"]].copy()
    filled["predicted_rate"] = filled["load_id"].map(by_id).round(2)
    if filled["predicted_rate"].isna().any() or len(filled) != len(template):
        raise ValueError("some template load_ids have no prediction")
    if (filled["predicted_rate"] <= 0).any():
        raise ValueError("non-positive prediction")
    filled.to_csv(config.PREDICTIONS_PATH, index=False)
    return filled


def main():
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    prep = prepare()
    train, valid = prep["train"], prep["valid"]
    fit = train[~train["is_outlier"]]
    print(f"training on {len(fit):,} loads (dropped {int(train['is_outlier'].sum())} mislabeled rates)")

    model = RateModel().fit(fit)
    for i, booster in enumerate(model.boosters):
        booster.save_model(str(config.ARTIFACTS_DIR / f"lgbm_seed{i}.txt"))
    model.feature_importance().round(1).to_csv(config.ARTIFACTS_DIR / "feature_importance.csv",
                                                header=["gain"])
    model.calendar.coef_.round(6).to_csv(config.ARTIFACTS_DIR / "calendar_coefficients.csv",
                                         header=["coef"])
    model.calendar.ramp_curve().round(6).rename_axis("days_to_quarter_end").to_csv(
        config.ARTIFACTS_DIR / "quarter_end_ramp.csv"
    )
    train[["load_id", "outlier_residual", "is_outlier"]].to_csv(
        config.ARTIFACTS_DIR / "outlier_flags.csv", index=False
    )

    # validation.csv -> validation_predictions.csv
    pred = model.predict(valid)
    filled = write_validation_predictions(valid, pred)
    print(f"wrote {config.PREDICTIONS_PATH.name}: {len(filled):,} rows, "
          f"rate range ${filled.predicted_rate.min():,.0f} - ${filled.predicted_rate.max():,.0f}")

    # december_chart_inputs.csv -> same file with predicted_rate filled
    dec_raw = pd.read_csv(config.DECEMBER_PATH, dtype={"date": str})
    dec = add_features(clean(december_frame(dec_raw, prep["cities"]), prep["stats"], prep["calendar"]))
    dec_pred = model.predict(dec)
    dec_out = dec_raw[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    dec_out["predicted_rate"] = np.round(dec_pred, 2)
    dec_out.to_csv(config.DECEMBER_PATH, index=False)
    breakdown = dec[["date", "day_of_week", "days_to_quarter_end"]].assign(
        market_index=dec["market_index"].round(5),
        calendar_log_offset=np.round(model.calendar.predict(dec), 5),
        predicted_rate=np.round(dec_pred, 2),
    )
    breakdown.to_csv(config.ARTIFACTS_DIR / "december_breakdown.csv", index=False)
    print(f"wrote {config.DECEMBER_PATH.relative_to(config.ROOT)}: 31 rows, "
          f"${dec_pred.min():,.2f} - ${dec_pred.max():,.2f}")


if __name__ == "__main__":
    main()
