"""Paths and constants shared by the pipeline."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"

PREDICTIONS_PATH = ROOT / "validation_predictions.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET = "posted_rate"
EQUIPMENT_TYPES = ["Dry Van", "Flatbed", "Reefer"]

# A load counts as a bad label if its log $/mile is more than 0.35 away from the
# out-of-fold model (below 0.70x or above 1.42x the expected rate). Normal loads
# have a residual std around 0.04 and the histogram is empty between ~0.2 and ~0.4,
# so 0.35 sits in that gap.
OUTLIER_LOG_THRESHOLD = 0.35

# Backtest folds: train on everything before `start`, score the next two months.
# Same horizon as the real task (Jan-Oct -> Nov-Dec).
BACKTEST_FOLDS = [
    ("2025-05-01", "2025-06-30"),
    ("2025-07-01", "2025-08-31"),
    ("2025-09-01", "2025-10-31"),
]

SEED = 42
