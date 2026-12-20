"""Accuracy metrics, honest model selection, prediction intervals and KPIs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .config import (HORIZON, HORIZON_BUCKETS, MIN_RESIDUALS, RESIDUAL_WINDOW, TEST_START,
                     WARNING_WINDOW)
from .models import MODEL_ORDER

BASELINE = "Naive persistence"


def add_period(bt: pd.DataFrame) -> pd.DataFrame:
    """validation: target day before 2025 | test: origin in 2025 | shock: straddles both."""
    cut = pd.Timestamp(TEST_START)
    bt = bt.copy()
    bt["period"] = np.select([bt["date"] < cut, bt["origin"] >= cut], ["validation", "test"], "shock")
    return bt


def score(actual, pred) -> dict:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    e, nz = p - a, a > 0
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "MAPE": 100 * np.abs(e[nz] / a[nz]).mean(),
            "WAPE": 100 * np.abs(e).sum() / a.sum(), "Bias": e.mean(), "n": len(a)}


def metrics_table(bt: pd.DataFrame) -> pd.DataFrame:
    """Metrics by target, period, horizon bucket and model, on reported days only."""
    bt = add_period(bt[bt["observed"]])
    buckets = {"all": (1, HORIZON)} | HORIZON_BUCKETS
    rows = []
    for (target, period), g in bt.groupby(["target", "period"]):
        for bucket, (lo, hi) in buckets.items():
            s = g[g["horizon"].between(lo, hi)]
            base = score(s["actual"], s[BASELINE])["MAE"]
            for m in MODEL_ORDER:
                r = score(s["actual"], s[m])
                rows.append({"target": target, "period": period, "horizon": bucket, "model": m,
                             **r, "skill_vs_naive_%": 100 * (1 - r["MAE"] / base)})
    return pd.DataFrame(rows)


def select(metrics: pd.DataFrame, period: str) -> dict:
    """Lowest MAE over all horizons in the given period, for each target."""
    t = metrics[(metrics["period"] == period) & (metrics["horizon"] == "all")]
    return {k: g.loc[g["MAE"].idxmin(), "model"] for k, g in t.groupby("target")}


def dm_test(bt: pd.DataFrame, target: str, model: str, period="test", horizons=(1, HORIZON)) -> dict:
    """Diebold-Mariano test against persistence.

    The loss is averaged over horizons per origin; HAC (Newey-West) errors handle the
    strong overlap between consecutive 28-day forecasts.
    """
    g = add_period(bt[bt["observed"] & (bt["target"] == target)])
    g = g[(g["period"] == period) & g["horizon"].between(*horizons)]
    d = (g[model] - g["actual"]).abs() - (g[BASELINE] - g["actual"]).abs()
    d = d.groupby(g["origin"]).mean()
    fit = sm.OLS(d.to_numpy(), np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 20})
    return {"target": target, "model": model, "horizons": f"{horizons[0]}-{horizons[1]}", "mean_loss_diff": float(fit.params[0]),
            "t_stat": float(fit.tvalues[0]), "p_value": float(fit.pvalues[0])}


# ---------------------------------------------------------------- uncertainty
class ErrorHistory:
    """Past log-scale forecast errors of one model, as an (origin x horizon) matrix.

    Only errors already known at a given date are ever used, so intervals and breach
    probabilities in the backtest are genuinely out of sample.
    """

    def __init__(self, bt: pd.DataFrame, target: str, model: str):
        g = bt[bt["target"] == target].sort_values(["origin", "horizon"])
        self.origins = pd.DatetimeIndex(g["origin"].unique())
        shape = (len(self.origins), HORIZON)
        self.pred = g[model].to_numpy().reshape(shape)
        self.actual = g["actual"].to_numpy(float).reshape(shape)
        self.observed = g["observed"].to_numpy().reshape(shape)
        self.err = np.log1p(self.actual) - np.log1p(self.pred)

    def _known(self, asof, h):
        idx = np.flatnonzero(self.origins + pd.Timedelta(days=h) <= asof)
        return idx[-RESIDUAL_WINDOW:]

    def interval(self, asof, pred, level=0.8):
        """Empirical interval per horizon; pools neighbouring horizons for stability."""
        lo, hi = np.full(HORIZON, np.nan), np.full(HORIZON, np.nan)
        for h in range(1, HORIZON + 1):
            idx = self._known(asof, min(h + 1, HORIZON))
            if len(idx) < MIN_RESIDUALS:
                continue
            cols = slice(max(h - 2, 0), min(h + 1, HORIZON))
            e = self.err[idx, cols][self.observed[idx, cols]]
            q = np.quantile(e, [(1 - level) / 2, (1 + level) / 2])
            lo[h - 1], hi[h - 1] = np.expm1(np.log1p(pred[h - 1]) + q).clip(min=0)
        return lo, hi

    def breach_probability(self, asof, pred, capacity, window=WARNING_WINDOW, cumulative=False):
        """P(load exceeds capacity at least once within ``window`` days).

        Replays whole historical error *paths* on the current forecast, so dependence
        between consecutive days is preserved.
        """
        idx = self._known(asof, window)
        if len(idx) < MIN_RESIDUALS:
            return np.full(window, np.nan) if cumulative else np.nan
        paths = np.expm1(np.log1p(pred[:window]) + self.err[idx, :window])
        hit = np.maximum.accumulate(paths > capacity, axis=1)
        return hit.mean(axis=0) if cumulative else float(hit[:, -1].mean())


def interval_coverage(bt, target, model, levels=(0.8, 0.95)) -> pd.DataFrame:
    eh, rows = ErrorHistory(bt, target, model), []
    for level in levels:
        for i, o in enumerate(eh.origins):
            lo, hi = eh.interval(o, eh.pred[i], level)
            ok = eh.observed[i] & ~np.isnan(lo)
            rows.append(pd.DataFrame({"origin": o, "horizon": np.arange(1, HORIZON + 1)[ok],
                                      "level": level, "width": (hi - lo)[ok],
                                      "inside": ((eh.actual[i] >= lo) & (eh.actual[i] <= hi))[ok]}))
    d = pd.concat(rows)
    d["period"] = np.select([d["origin"] < TEST_START, d["origin"] < "2025-07-01"],
                            ["validation", "test Jan-Jun 2025"], "test Jul-Dec 2025")
    out = d.groupby(["period", "level"]).agg(coverage=("inside", "mean"), mean_width=("width", "mean"))
    return out.reset_index().assign(target=target, model=model)


# ---------------------------------------------------------------- early warning
def warning_history(bt, daily, model, factor) -> pd.DataFrame:
    """For every origin: capacity line, breach probability, and whether a breach followed."""
    eh = ErrorHistory(bt, "care_load", model)
    capacity = factor * daily["care_load"].rolling(28).mean()
    rows = []
    for i, o in enumerate(eh.origins):
        cap = capacity.loc[o]
        w = slice(0, WARNING_WINDOW)
        seen = eh.observed[i, w]
        complete = o + pd.Timedelta(days=WARNING_WINDOW) <= daily.index[-1]
        hit = seen & (eh.actual[i, w] > cap)
        rows.append({"origin": o, "load": daily["care_load"].loc[o], "capacity": cap,
                     "already_above": daily["care_load"].loc[o] > cap,
                     "probability": eh.breach_probability(o, eh.pred[i], cap),
                     "breach": float(hit.any()) if complete else np.nan,
                     "days_to_breach": float(np.argmax(hit) + 1) if complete and hit.any() else np.nan})
    return pd.DataFrame(rows)


def warning_scores(w: pd.DataFrame, threshold: float) -> dict:
    """Precision / recall / Brier on days when the line had not been crossed yet."""
    d = w[~w["already_above"]].dropna(subset=["probability", "breach"])
    alarm, y = d["probability"] >= threshold, d["breach"] == 1
    tp = int((alarm & y).sum())
    p = tp / alarm.sum() if alarm.sum() else np.nan
    r = tp / y.sum() if y.sum() else np.nan
    base = y.mean()
    return {"threshold": threshold, "days": len(d), "breach_days": int(y.sum()),
            "alarms": int(alarm.sum()), "precision": p, "recall": r,
            "f1": 2 * tp / (alarm.sum() + y.sum()) if tp else 0.0,
            "brier": float(((d["probability"] - y) ** 2).mean()),
            "brier_no_skill": float(base * (1 - base))}


def lead_times(w: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Surge lead time: days between the first alarm of a surge episode and the breach itself.

    An episode is a run of days that are each followed by a breach within the warning
    window; runs more than 14 days apart count as separate episodes.
    """
    d = w[~w["already_above"] & (w["breach"] == 1)].dropna(subset=["probability"])
    episode = (d["origin"].diff().dt.days > WARNING_WINDOW).cumsum()
    rows = []
    for _, g in d.groupby(episode):
        a = g[g["probability"] >= threshold]
        rows.append({"episode_start": g["origin"].iloc[0], "warned": len(a) > 0,
                     "first_alarm": a["origin"].iloc[0] if len(a) else pd.NaT,
                     "lead_days": a["days_to_breach"].iloc[0] if len(a) else 0.0})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- KPIs
def stability_index(bt, target, model, period="test") -> float:
    """100 - average % revision of the forecast for the same day between two reports."""
    g = add_period(bt[(bt["target"] == target)])
    p = g[g["period"] == period].pivot(index="origin", columns="date", values=model)
    return float(100 - 100 * p.diff().abs().stack().mean() / p.stack().mean())


def robustness(bt, target, model) -> dict:
    """Long-term reliability: share of calendar months where the model beats persistence."""
    g = bt[bt["observed"] & (bt["target"] == target)]
    mo = g["origin"].dt.to_period("M")
    a = (g[model] - g["actual"]).abs().groupby(mo).mean()
    b = (g[BASELINE] - g["actual"]).abs().groupby(mo).mean()
    return {"months_won": int((a < b).sum()), "months": len(a), "share_%": float(100 * (a < b).mean())}


# ---------------------------------------------------------------- validating the alarm
def unbreached(w: pd.DataFrame) -> pd.DataFrame:
    """Days on which an alarm is meaningful: line not yet crossed, outcome known."""
    return w[~w["already_above"]].dropna(subset=["probability", "breach"])


def confusion(w: pd.DataFrame, threshold: float) -> dict:
    d = unbreached(w)
    alarm, y = d["probability"] >= threshold, d["breach"] == 1
    return {"true_positive": int((alarm & y).sum()), "false_positive": int((alarm & ~y).sum()),
            "false_negative": int((~alarm & y).sum()), "true_negative": int((~alarm & ~y).sum())}


def precision_recall(w: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Precision-recall curve and average precision."""
    from sklearn.metrics import average_precision_score, precision_recall_curve

    d = unbreached(w)
    p, r, _ = precision_recall_curve(d["breach"], d["probability"])
    return (pd.DataFrame({"precision": p, "recall": r}),
            float(average_precision_score(d["breach"], d["probability"])))


def reliability(w: pd.DataFrame, edges=(0, .2, .4, .6, .8, 1.0)) -> pd.DataFrame:
    """Calibration: forecast probability against how often a breach really followed."""
    d = unbreached(w)
    g = d.groupby(pd.cut(d["probability"], edges, include_lowest=True), observed=True)
    out = g.agg(forecast=("probability", "mean"), observed=("breach", "mean"), days=("breach", "size"))
    out.insert(0, "range", [f"{max(i.left, 0):.0%}-{i.right:.0%}" for i in out.index])
    return out.reset_index(drop=True)


def high_risk_cutoff(val: pd.DataFrame, start: float, precision=0.80, min_alarms=20) -> float:
    """Lowest level above ``start`` at which 80% of validation alarms were right."""
    for t in np.arange(start + 0.05, 0.96, 0.05).round(2):
        s = warning_scores(val, t)
        if s["alarms"] >= min_alarms and s["precision"] >= precision:
            return float(t)
    return round(min(2 * start, 0.9), 2)


def risk_bands(w: pd.DataFrame, elevated: float, high: float) -> pd.DataFrame:
    """Do the LOW / ELEVATED / HIGH bands separate real outcomes?"""
    d = unbreached(w)
    band = pd.cut(d["probability"], [-1, elevated, high, 2], right=False, labels=["LOW", "ELEVATED", "HIGH"])
    out = d.groupby(band, observed=False)["breach"].agg(days="size", breaches="sum", breach_rate="mean")
    return out.rename_axis("band").reset_index()
