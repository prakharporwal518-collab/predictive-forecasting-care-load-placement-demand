"""Every project-wide setting lives here, so experiments are changed in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "HHS_Unaccompanied_Alien_Children_Program.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "daily_series.csv"
OUTPUTS = ROOT / "outputs"
FIGURES = ROOT / "reports" / "figures"

# Forecast targets -> label shown to users
TARGETS = {
    "care_load": "Children in HHS care",
    "discharges": "Daily discharges from HHS care",
    "transfers": "Daily transfers into HHS",
}

HORIZON = 28                     # days ahead
HORIZON_BUCKETS = {"1-7 days": (1, 7), "8-14 days": (8, 14), "15-28 days": (15, 28)}

# Walk-forward design
BACKTEST_START = "2023-11-01"    # first forecast origin (about 9 months of history before it)
TEST_START = "2025-01-01"        # everything from here on is never used to choose a model
REFIT_EVERY_DAYS = 28            # model parameters are re-estimated on this cadence

# Prediction intervals / probabilities
RESIDUAL_WINDOW = 120            # most recent completed forecast origins used as error history
MIN_RESIDUALS = 30

# Early warning: a "breach" is care load above capacity within the warning window
WARNING_WINDOW = 14
CAPACITY_FACTOR = 1.05           # default capacity line = 105% of the trailing 28-day average

SEED = 42
