"""Checks for files uploaded to the dashboard.

Errors stop the upload. Warnings are shown to the user but the file is still used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import RENAME, VALUE_COLS, to_daily

MIN_REPORTS = 120                       # enough history to fit every model
EARLIEST_LAST_REPORT = "2024-04-01"     # error history for intervals starts shortly before this
MAX_PLAUSIBLE = {"apprehended": 2000, "cbp_custody": 10000, "transfers": 2000,
                 "care_load": 30000, "discharges": 2000}
MAX_DAILY_CHANGE = 0.25


@dataclass
class UploadCheck:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    data: pd.DataFrame | None = None

    @property
    def ok(self) -> bool:
        return not self.errors


def _lines(mask) -> str:
    """Row numbers as seen in a spreadsheet (the header is row 1)."""
    rows = [str(i + 2) for i in np.flatnonzero(mask)]
    return ", ".join(rows[:5]) + (f" and {len(rows) - 5} more" if len(rows) > 5 else "")


def check_upload(source, today=None) -> UploadCheck:
    res, today = UploadCheck(), pd.Timestamp(today or pd.Timestamp.now()).normalize()
    try:
        raw = pd.read_csv(source, dtype=str, skip_blank_lines=False)
    except Exception:
        res.errors.append("The file could not be read as a CSV.")
        return res
    raw.columns = [str(c).strip().rstrip("*").strip() for c in raw.columns]
    missing = [c for c in RENAME if c not in raw.columns]
    if missing:
        res.errors.append("Missing columns: " + "; ".join(missing))
        return res
    extra = [c for c in raw.columns if c not in RENAME]
    if extra:
        res.warnings.append(f"{len(extra)} extra column(s) were ignored and not kept.")

    df = raw[list(RENAME)].rename(columns=RENAME)
    blank = df.isna().all(axis=1)
    values = pd.DataFrame(index=df.index)
    values["date"] = pd.to_datetime(df["date"], format="mixed", errors="coerce")
    bad = values["date"].isna() & ~blank
    if bad.any():
        res.errors.append(f"Dates missing or not readable in row(s) {_lines(bad)}.")
    label = {v: k for k, v in RENAME.items()}
    for c in VALUE_COLS:
        text = df[c].str.replace(",", "", regex=False).str.strip()
        num = pd.to_numeric(text, errors="coerce").replace([np.inf, -np.inf], np.nan)
        empty = (text.isna() | (text == "")) & ~blank
        invalid = num.isna() & ~empty & ~blank
        if empty.any():
            res.errors.append(f"'{label[c]}' is empty in row(s) {_lines(empty)}.")
        if invalid.any():
            res.errors.append(f"'{label[c]}' is not a number in row(s) {_lines(invalid)}.")
        if (num < 0).any():
            res.errors.append(f"'{label[c]}' is negative in row(s) {_lines(num < 0)}.")
        if (num > MAX_PLAUSIBLE[c]).any():
            res.errors.append(f"'{label[c]}' is above {MAX_PLAUSIBLE[c]:,}, the largest plausible value, "
                              f"in row(s) {_lines(num > MAX_PLAUSIBLE[c])}.")
        values[c] = num
    if (values["date"] > today).any():
        res.errors.append(f"Dates in the future in row(s) {_lines(values['date'] > today)}.")

    clean = values[~blank]
    same = clean.duplicated()
    if same.any():
        res.warnings.append(f"{int(same.sum())} exact duplicate row(s) were removed.")
        clean = clean[~same]
    clash = clean["date"].duplicated(keep=False) & clean["date"].notna()
    if clash.any():
        dates = clean.loc[clash, "date"].dt.strftime("%d %b %Y").unique()[:3]
        res.errors.append("The same date appears with different values: " + ", ".join(dates) + ".")
    if res.errors:
        return res

    clean = clean.sort_values("date").set_index("date")
    if len(clean) < MIN_REPORTS:
        res.errors.append(f"Only {len(clean)} reports found; at least {MIN_REPORTS} are needed.")
        return res
    if clean.index[-1] < pd.Timestamp(EARLIEST_LAST_REPORT):
        res.errors.append(f"The last report must be {pd.Timestamp(EARLIEST_LAST_REPORT):%d %b %Y} or later.")
        return res
    gaps = clean.index.to_series().diff().dt.days
    if gaps.max() > 14:
        res.warnings.append(f"There is a gap of {int(gaps.max())} days before {gaps.idxmax():%d %b %Y}.")
    jump = clean["care_load"].pct_change().abs()
    if (jump > MAX_DAILY_CHANGE).any():
        res.warnings.append(f"Care load changes by {jump.max():.0%} between two reports on {jump.idxmax():%d %b %Y}. "
                            "Check for a typing error.")
    res.data = to_daily(clean)
    return res
