"""Feature engineering for the machine-learning models.

One training row is a (origin day, horizon) pair. The models learn the *log change* from
the latest level instead of the raw count. This matters here: tree models cannot predict
outside the range they were trained on, and care load fell from 11,500 to about 2,000.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from .config import HORIZON


def _log(x):
    return np.log1p(x)


def origin_features(daily: pd.DataFrame, target: str) -> pd.DataFrame:
    """Features known at the end of each day. Uses that day and earlier days only."""
    y = daily[target]
    ly = _log(y)
    net = daily["transfers"] - daily["discharges"]
    out = pd.DataFrame(index=daily.index)
    out["level"] = ly
    for lag in (1, 7, 14):                                  # lag features
        out[f"lag_{lag}"] = ly.shift(lag) - ly
    for win in (7, 14):                                     # rolling mean and variance
        roll = y.rolling(win)
        out[f"roll_mean_{win}"] = _log(roll.mean()) - ly
        out[f"roll_cv_{win}"] = roll.std() / (roll.mean() + 1)
    load = daily["care_load"]
    out["net_pressure"] = net / load * 100                  # transfers - discharges
    out["net_pressure_7"] = net.rolling(7).mean() / load * 100
    out["net_pressure_14"] = net.rolling(14).mean() / load * 100
    out["cbp_custody_ratio"] = daily["cbp_custody"] / load * 100   # upstream pipeline
    out["apprehended_7"] = daily["apprehended"].rolling(7).mean() / load * 100
    out["origin_dow"] = daily.index.dayofweek
    return out


def supervised(daily: pd.DataFrame, target: str, origins: pd.DatetimeIndex,
               horizon: int = HORIZON) -> pd.DataFrame:
    """Expand origins into (origin, h) rows and add calendar features of the target day.

    Columns ``_y`` (log-change target) and ``_scored`` (target day reported) are only for
    training; they are NaN / False where the target day lies beyond the data.
    """
    base = origin_features(daily, target)
    ly = _log(daily[target]).to_numpy()
    obs = daily["observed"].to_numpy()
    pos = daily.index.get_indexer(origins)
    n, h = len(pos), np.arange(1, horizon + 1)
    P, H = np.repeat(pos, horizon), np.tile(h, n)
    X = base.iloc[P].reset_index(drop=True)
    X["horizon"] = H
    dates = daily.index[P] + pd.to_timedelta(H, unit="D")
    X["target_dow"] = dates.dayofweek
    X["target_month"] = dates.month
    hol = USFederalHolidayCalendar().holidays(daily.index[0], dates.max())
    X["target_holiday"] = dates.isin(hol).astype(int)
    # most recent known value on the same weekday as the target day
    same = P + H - 7 * np.ceil(H / 7).astype(int)
    X["same_weekday"] = np.where(same >= 0, ly[np.clip(same, 0, None)], np.nan) - ly[P]
    tgt = P + H
    ok = tgt < len(ly)
    clipped = np.clip(tgt, 0, len(ly) - 1)
    X["_y"] = np.where(ok, ly[clipped], np.nan) - ly[P]
    X["_scored"] = ok & obs[clipped]
    X["_target_pos"] = tgt
    return X


def feature_names(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if not c.startswith("_")]
