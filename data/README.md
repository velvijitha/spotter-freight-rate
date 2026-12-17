Put the data files from Spotter here:

- `train_test.csv`: 48,000 labeled loads (Jan-Oct 2025)
- `validation.csv`: 12,000 loads to predict (Nov-Dec 2025)
- `validation_predictions_template.csv`: the 12,000 `load_id`s
- `december_chart_inputs.csv`: 31 fixed-lane December rows. This one is in the repo with
  `predicted_rate` already filled in by `python -m src.train_predict`.

I haven't committed the raw data files.
