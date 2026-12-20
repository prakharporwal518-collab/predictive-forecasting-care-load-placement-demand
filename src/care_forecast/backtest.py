"""Expanding-window walk-forward validation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BACKTEST_START, HORIZON, REFIT_EVERY_DAYS
from .models import MODELS, add_ensemble


def walk_forward(daily: pd.DataFrame, target: str, start: str = BACKTEST_START,
                 refit_days: int = REFIT_EVERY_DAYS, models=MODELS, verbose=False) -> pd.DataFrame:
    """Forecast 1..HORIZON days from every reported day since ``start``.

    Within each block, parameters are fitted only on data up to the first origin of the
    block. Returns a long table: origin, horizon, date, observed, actual, one column per model.
    """
    origins = daily.index[daily["observed"] & (daily.index >= pd.Timestamp(start))]
    frames, block_start = [], origins[0]
    while block_start <= origins[-1]:
        block = origins[(origins >= block_start)
                        & (origins < block_start + pd.Timedelta(days=refit_days))]
        if len(block):
            train = daily.loc[:block[0]]
            seen = daily.loc[:block[-1]]
            preds = {m.name: m().fit(train, target).predict(seen, target, block) for m in models}
            if len(models) == len(MODELS):
                preds = add_ensemble(preds)
            frames.append(_to_long(block, preds))
            if verbose:
                print(f"  {target}: block from {block[0]:%Y-%m-%d} done", flush=True)
        block_start += pd.Timedelta(days=refit_days)
    out = pd.concat(frames, ignore_index=True)
    out["observed"] = out["date"].map(daily["observed"]).fillna(False).astype(bool)
    out["actual"] = out["date"].map(daily[target])       # interpolated where not observed
    out.insert(0, "target", target)
    return out


def _to_long(origins, preds) -> pd.DataFrame:
    h = np.tile(np.arange(1, HORIZON + 1), len(origins))
    o = origins.repeat(HORIZON)
    df = pd.DataFrame({"origin": o, "horizon": h, "date": o + pd.to_timedelta(h, unit="D")})
    for name, p in preds.items():
        df[name] = p.ravel().round(2)
    return df
