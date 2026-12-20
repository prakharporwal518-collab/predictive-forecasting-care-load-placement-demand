"""Load, validate and regularise the raw HHS file."""
from __future__ import annotations

import pandas as pd

RENAME = {
    "Date": "date",
    "Children apprehended and placed in CBP custody": "apprehended",
    "Children in CBP custody": "cbp_custody",
    "Children transferred out of CBP custody": "transfers",
    "Children in HHS Care": "care_load",
    "Children discharged from HHS Care": "discharges",
}
VALUE_COLS = [c for c in RENAME.values() if c != "date"]


def load_raw(source) -> pd.DataFrame:
    """Read the CSV (path or file-like) and return one clean row per reported day.

    Fixes three problems in the raw file: 450 fully blank rows, thousands separators
    stored as text ("2,484"), and a footnote asterisk in a column name.
    """
    df = pd.read_csv(source, dtype=str).dropna(how="all")
    df.columns = [c.strip().rstrip("*").strip() for c in df.columns]
    missing = set(RENAME) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    df = df[list(RENAME)].rename(columns=RENAME)
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    for col in VALUE_COLS:
        df[col] = pd.to_numeric(df[col].str.replace(",", "", regex=False))
    df = df.sort_values("date").set_index("date")
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    """Fail loudly rather than forecasting from a broken file."""
    if df.index.has_duplicates:
        raise ValueError("Duplicate dates found.")
    if df.isna().any().any():
        raise ValueError("Missing values found inside reported rows.")
    if (df < 0).any().any():
        raise ValueError("Negative counts found.")


def to_daily(reported: pd.DataFrame) -> pd.DataFrame:
    """Put the series on a continuous daily calendar.

    Unreported days are linearly interpolated so lag features exist, and are flagged with
    ``observed = False``. Interpolated days are never used as a training target, as a
    forecast origin, or for scoring. Because every origin is a reported day, the values
    interpolated before it only depend on reports already published at that point.
    """
    daily = reported.asfreq("D")
    daily["observed"] = daily["care_load"].notna()
    daily[VALUE_COLS] = daily[VALUE_COLS].interpolate("linear")
    return daily
