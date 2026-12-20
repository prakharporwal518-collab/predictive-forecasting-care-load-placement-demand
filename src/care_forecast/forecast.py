"""Live forecasts and what-if scenarios (used by the pipeline and the dashboard)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZON
from .models import MODELS, add_ensemble


def forecast_all(daily: pd.DataFrame, targets) -> pd.DataFrame:
    """Fit every model on all data and forecast HORIZON days past the last report."""
    last = daily.index[daily["observed"]][-1:]
    frames = []
    for t in targets:
        preds = add_ensemble({m.name: m().fit(daily, t).predict(daily, t, last) for m in MODELS})
        f = pd.DataFrame({k: v[0] for k, v in preds.items()})
        f.insert(0, "date", last[0] + pd.to_timedelta(np.arange(1, HORIZON + 1), unit="D"))
        f.insert(0, "horizon", np.arange(1, HORIZON + 1))
        f.insert(0, "target", t)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def scenario(load, transfers, discharges, intake_change=0.0, discharge_change=0.0,
             ramp_days=7) -> np.ndarray:
    """Shift a baseline care-load forecast by changed daily flows.

    Changes are fractions (0.25 = +25%) that phase in linearly over ``ramp_days``. Extra
    intake adds to the load and extra discharges reduce it, day by day. This is accounting
    on top of the forecast, not a causal model.
    """
    load, tr, dis = (np.asarray(v, float) for v in (load, transfers, discharges))
    ramp = np.minimum(np.arange(1, len(load) + 1) / max(ramp_days, 1), 1)
    delta = ramp * (intake_change * tr - discharge_change * dis)
    return np.clip(load + np.cumsum(delta), 0, None)
