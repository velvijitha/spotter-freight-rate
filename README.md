# Freight rate prediction (Spotter take-home)

This model predicts `posted_rate` for truckload freight. I trained it on the 48,000 labeled loads from
Jan-Oct 2025 (`data/train_test.csv`). Then I used it to predict the 12,000 loads in Nov-Dec 2025
(`data/validation.csv`) and the fixed-lane December chart.

The full write-up is in `reports/Freight_Rate_Model_Report.pdf`, with the Word version next to it.

## Results

Validation follows time. I trained on everything before May, July and September, and each time scored
the next two months, which is the same horizon as the real task. These are averages over the three
folds, on clean loads:

| Model | MAE | MAPE |
|---|---|---|
| Equipment median $/mile | $167 | 8.33% |
| Lane + equipment median $/mile | $112 | 4.60% |
| Ridge regression on log $/mile | $70 | 3.00% |
| LightGBM with time features in the trees (my first version) | $45 | 1.90% |
| **Calendar curve + LightGBM (final)** | **$41** | **1.71%** |

A random 5-fold split reports 1.31%. That's too optimistic, because the model gets to see neighbouring
days. I also hid 8 cities from training to mimic the 8 new cities in the validation file. Error on
loads touching those cities was 2.09%, vs 1.96% on the rest.

## Setup

Python 3.10 or newer (I used 3.12).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Put the four data files from Spotter in `data/`:

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

## Running it

```bash
python -m src.eda            # data-quality numbers + figures                 (~1 min)
python -m src.validate       # backtest, baselines, ablations, extra checks   (~10 min)
python -m src.train_predict  # final model -> validation_predictions.csv + December rows  (~2 min)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.make_report    # rebuilds reports/Freight_Rate_Model_Report.docx
```

To regenerate the submission files you only need `src.train_predict`. `src.validate` runs on its own.
To export the report to PDF on Windows (needs Word): `powershell -ExecutionPolicy Bypass -File scripts\docx_to_pdf.ps1`

## What's where

```
src/
  config.py         paths, bad-label threshold, backtest folds
  data.py           loading + cleaning (weights, market_index, city coordinates)
  outliers.py       finds bad posted_rate labels
  features.py       features
  model.py          calendar curve + LightGBM (RateModel)
  baselines.py      simple models to compare against
  pipeline.py       shared prep + metrics
  eda.py            data-quality numbers and figures
  validate.py       backtest, ablations, cold-start test, quote_signal check
  train_predict.py  final training + output files
  make_report.py    builds the report from the saved results
score.py            Spotter's scorer, unchanged
reports/            report, figures, result tables
artifacts/          saved models, feature importance, calendar curve, outlier flags
```

## Notes on the approach

**What drives the rate.** It's roughly distance times rate per mile, so I model log($/mile).
- Per-mile rates fall with distance, and the region matters on top of that.
- Reefer and Flatbed cost more than Dry Van, and heavy loads cost about 6% more than light ones.
- `market_index` is one value per day for the whole market. It has a weekly cycle (high on
  Thursday, low on Sunday/Monday), and rates move about 10% per point.
- After taking all of that out, a saw-tooth is left. Rates climb over the last 30-45 days of each
  quarter, drop on the 1st, and each quarter starts a bit higher than the one before.

**Data problems.**
- 677 rates (1.4%) are off by 2-6x, and there's a clear gap between them and everything else.
  I flagged them with an out-of-fold model and dropped them from training.
- `quote_signal` leaks the target. In training it tracks $/mile almost perfectly (corr 0.997),
  but it's flipped in some months and noise in August. In Nov-Dec it doesn't relate to the rate at
  all, which I checked against model predictions since there are no labels. So I left it out.
- Negative weights are sign errors, so I take abs(). Missing weights get the equipment median plus a
  flag, and missing `market_index` values get that day's median plus a flag.
- 8 cities only appear in the validation file, so the model uses coordinates and distance instead
  of city names.

**Model.** LightGBM on log($/mile) handles the lane, load and market effects. My first version also
gave the trees raw time features. It backtested at 1.90%, but the December forecast barely rose
towards the quarter end, because the trees learned specific dates ("late June is expensive") rather
than the pattern. So I moved the calendar into a small linear curve: a price level per quarter plus a
quarter-end ramp per equipment type. It's fitted in turns with LightGBM. That brought the backtest
to 1.71% and gave a proper quarter-end climb in December. The final prediction averages 3 seeds.

**December chart.** The chart rows have no `market_index`, so each date uses that day's median
from `validation.csv`. The predictions follow its weekly cycle on top of the quarter-end climb into
31 December, going from $834 on Dec 1 to $879 on Dec 31.
