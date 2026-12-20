"""Figures for the report and README (matplotlib)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from .config import CAPACITY_FACTOR, FIGURES, TARGETS, TEST_START
from .evaluate import ErrorHistory, add_period, precision_recall
from .models import MODEL_ORDER

BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#9a9890", "#23221f"
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 160, "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#c9c7bf", "axes.grid": True,
    "grid.color": "#ebe9e3", "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlesize": 11, "text.color": INK,
    "axes.labelcolor": "#55534c", "xtick.color": "#55534c", "ytick.color": "#55534c",
    "legend.frameon": False, "lines.linewidth": 1.8})


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name)
    plt.close(fig)


def _months(ax, n=4):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=n))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))


def overview(rep):
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True, height_ratios=[1.2, 1])
    ax[0].plot(rep["care_load"], color=BLUE)
    i = rep["care_load"].idxmax()
    ax[0].annotate(f"Peak {rep['care_load'].max():,.0f} ({i:%d %b %Y})", (i, rep["care_load"].max()),
                   xytext=(12, -4), textcoords="offset points")
    ax[0].set(title="Children in HHS care", ylim=(0, None))
    for c, col, lab in [("transfers", BLUE, "Transfers in"), ("discharges", ORANGE, "Discharges out")]:
        ax[1].plot(rep[c].rolling(7).mean(), color=col, label=lab)
    ax[1].set(title="Daily flows (average of 7 reports)", ylim=(0, None))
    ax[1].legend(ncol=2)
    for a in ax:
        a.axvline(pd.Timestamp(TEST_START), color=GREY, ls="--", lw=1)
    ax[0].text(pd.Timestamp(TEST_START), ax[0].get_ylim()[1] * .95, "  test period", color="#55534c")
    _months(ax[1])
    _save(fig, "01_overview.png")


def reporting(rep):
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    cnt = rep.groupby(rep.index.dayofweek).size().reindex(range(7), fill_value=0)
    ax[0].bar(names, cnt, color=[ORANGE if v < 10 else BLUE for v in cnt], width=.65)
    for x, v in enumerate(cnt):
        ax[0].text(x, v + 2, v, ha="center")
    ax[0].set_title("Reports published per weekday")
    gap = rep.index.to_series().diff().dt.days
    dh, net = rep["care_load"].diff(), rep["transfers"] - rep["discharges"]
    g = pd.DataFrame({"a": dh, "b": net})[gap.isin([1, 3])].groupby(gap).mean()
    x = np.arange(2)
    for k, (c, col, lab) in enumerate([("a", BLUE, "Actual change in load"), ("b", ORANGE, "Transfers − discharges")]):
        bars = ax[1].bar(x + (k - .5) * .36, g[c], .34, color=col, label=lab)
        ax[1].bar_label(bars, fmt="%+.0f", padding=2)
    ax[1].axhline(0, color=GREY, lw=1)
    ax[1].margins(y=.18)
    ax[1].set_xticks(x, ["1-day gap", "3-day (weekend) gap"])
    ax[1].set_title("Mean change between reports")
    ax[1].legend(fontsize=8, loc="lower left")
    ax[1].grid(axis="x", visible=False)
    _save(fig, "02_reporting_pattern.png")


def decomposition(daily):
    r = STL(np.log(daily["care_load"]), period=7, robust=True).fit()
    fig, ax = plt.subplots(3, 1, figsize=(9, 5.6), sharex=True)
    ax[0].plot(np.exp(r.trend), color=BLUE)
    ax[0].set(title="Trend (children)", ylim=(0, None))
    ax[1].plot(100 * r.seasonal, color=BLUE, lw=.8)
    ax[1].set_title("Weekly seasonality (% of level)")
    ax[2].plot(100 * r.resid, color=BLUE, lw=.8)
    ax[2].set_title("Residual (% of level)")
    _months(ax[2])
    _save(fig, "03_decomposition.png")


def regimes(daily):
    d = daily[daily["observed"]]
    yr = d.index.year
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
    for a, c, t in zip(ax, ["care_load", "transfers", "discharges"], ["Care load", "Transfers / day", "Discharges / day"]):
        b = a.boxplot([d.loc[yr == y, c] for y in (2023, 2024, 2025)], patch_artist=True, widths=.55,
                      flierprops={"markersize": 2, "markeredgecolor": GREY}, medianprops={"color": INK})
        for p in b["boxes"]:
            p.set(facecolor="#bcd6f5", edgecolor=BLUE)
        a.set_xticklabels([2023, 2024, 2025])
        a.set(title=t, ylim=(0, None))
        a.grid(axis="x", visible=False)
    _save(fig, "04_regimes.png")


def model_comparison(metrics):
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.7), sharey=True)
    for a, (t, lab) in zip(ax, TARGETS.items()):
        q = metrics[(metrics["target"] == t) & (metrics["period"] == "test") & (metrics["horizon"] == "all")]
        v = q.set_index("model")["MAE"].reindex(MODEL_ORDER[::-1])
        base = v["Naive persistence"]
        bars = a.barh(v.index, v, color=[GREY if m.startswith(("Naive", "Moving")) else BLUE for m in v.index], height=.65)
        a.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        a.axvline(base, color=ORANGE, ls="--", lw=1.2)
        a.margins(x=.2)
        a.grid(axis="y", visible=False)
        a.set_title(lab, fontsize=10)
        a.set_xlabel("MAE, 2025 test")
    _save(fig, "05_model_comparison.png")


def horizon_error(bt):
    d = add_period(bt[bt["observed"]])
    d = d[d["period"] == "test"]
    show = {"Naive persistence": GREY, "Exponential smoothing": GREEN, "SARIMA": BLUE, "Gradient boosting": ORANGE}
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.5))
    for a, (t, lab) in zip(ax, TARGETS.items()):
        g = d[d["target"] == t]
        for m, c in show.items():
            a.plot((g[m] - g["actual"]).abs().groupby(g["horizon"]).mean(), color=c, label=m)
        a.set_title(lab, fontsize=10)
        a.set(xlabel="Days ahead", ylim=(0, None))
    ax[0].set_ylabel("MAE, 2025 test")
    ax[0].legend(fontsize=8)
    _save(fig, "06_horizon_error.png")


def backtest_lines(bt, daily, model):
    g = bt[(bt["target"] == "care_load") & bt["observed"]]
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    for a, h in zip(ax, (7, 28)):
        s = g[g["horizon"] == h].set_index("date")
        a.plot(s["actual"], color=INK, lw=1.4, label="Actual")
        a.plot(s[model], color=ORANGE, lw=1.4, label=f"{model}, made {h} days earlier")
        a.set(title=f"{h}-day-ahead forecasts", ylim=(0, None))
        a.legend()
    _months(ax[1], 3)
    _save(fig, "07_backtest_forecasts.png")


def early_warning(w, warning):
    d = w[w["origin"] >= TEST_START]
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)
    ax[0].plot(d["origin"], d["load"], color=BLUE, label="Care load")
    ax[0].plot(d["origin"], d["capacity"], color=ORANGE, ls="--", label=f"Capacity line ({CAPACITY_FACTOR:.0%} of 28-day average)")
    ax[0].set_title("Care load against a rolling capacity line, 2025")
    ax[0].legend()
    ax[1].fill_between(d["origin"], d["probability"], color="#bcd6f5", step="mid")
    ax[1].axhline(warning["threshold"], color=ORANGE, ls="--", label=f"Alarm threshold {warning['threshold']:.0%}")
    b = d[d["breach"] == 1]
    ax[1].scatter(b["origin"], np.full(len(b), 1.04), marker="|", s=30, color=INK, label="Breach followed within 14 days")
    ax[1].set(title="Predicted probability of a breach in the next 14 days", ylim=(0, 1.1))
    ax[1].legend(loc="upper center", ncol=2, bbox_to_anchor=(.5, -.14))
    _months(ax[1], 2)
    _save(fig, "08_early_warning.png")


def live_forecast(bt, daily, fc, deployed):
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6))
    last = daily.index[daily["observed"]][-1]
    for a, (t, lab) in zip(ax, TARGETS.items()):
        hist = daily.loc[daily["observed"], t].iloc[-60:]
        g = fc[fc["target"] == t]
        eh, p = ErrorHistory(bt, t, deployed[t]), g[deployed[t]].to_numpy()
        for lvl, al in ((.95, .18), (.8, .32)):
            lo, hi = eh.interval(last, p, lvl)
            a.fill_between(g["date"], lo, hi, color=BLUE, alpha=al, lw=0, label=f"{lvl:.0%} interval")
        a.plot(hist, color=INK, lw=1.3, label="Reported")
        a.plot(g["date"], p, color=BLUE, label="Forecast")
        a.set_title(f"{lab}\n({deployed[t]})", fontsize=9.5)
        a.xaxis.set_major_locator(mdates.MonthLocator())
        a.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        a.set_ylim(0 if t != "care_load" else None, None)
    ax[0].legend(fontsize=8, loc="upper left")
    _save(fig, "09_live_forecast.png")


def feature_importance(imp):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
    for a, (t, lab) in zip(ax, TARGETS.items()):
        g = imp[imp["target"] == t].nlargest(8, "importance").iloc[::-1]
        a.barh(g["feature"], g["importance"], color=BLUE, height=.65)
        a.set_title(lab, fontsize=10)
        a.grid(axis="y", visible=False)
    ax[1].set_xlabel("Gradient boosting feature importance")
    _save(fig, "10_feature_importance.png")


def make_all(rep, daily, bt, metrics, fc, w, warning, imp, cov, selected, deployed):
    overview(rep)
    reporting(rep)
    decomposition(daily)
    regimes(daily)
    model_comparison(metrics)
    horizon_error(bt)
    backtest_lines(bt, daily, selected["care_load"])
    early_warning(w, warning)
    live_forecast(bt, daily, fc, deployed)
    feature_importance(imp)


def alarm_evaluation(test, info, bands, calib):
    """Confusion matrix, precision-recall, calibration and risk bands on the 2025 test year."""
    fig, ax = plt.subplots(2, 2, figsize=(9, 7.2))
    t = info["test"]
    cm = np.array([[t["true_negative"], t["false_positive"]], [t["false_negative"], t["true_positive"]]])
    ax[0, 0].imshow(cm, cmap="Blues", vmax=cm.max() * 1.6)
    for (i, j), v in np.ndenumerate(cm):
        ax[0, 0].text(j, i, v, ha="center", va="center", fontsize=15, weight="bold")
    ax[0, 0].set_xticks([0, 1], ["No alarm", "Alarm"])
    ax[0, 0].set_yticks([0, 1], ["No breach", "Breach"])
    ax[0, 0].set_title(f"Confusion matrix (days, F1 = {t['f1']:.2f})")
    ax[0, 0].grid(False)
    curve, ap = precision_recall(test)
    ax[0, 1].plot(curve["recall"], curve["precision"], color=BLUE)
    ax[0, 1].axhline(t["breach_days"] / t["days"], color=GREY, ls="--", lw=1, label="No skill")
    ax[0, 1].scatter([t["recall"]], [t["precision"]], color=ORANGE, zorder=3, label=f"Alarm level {info['threshold']:.0%}")
    ax[0, 1].set(title=f"Precision-recall (average precision {ap:.2f})", xlabel="Recall", ylabel="Precision",
                 xlim=(0, 1.02), ylim=(0, 1.05))
    ax[0, 1].legend(loc="lower left")
    ax[1, 0].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="Perfect")
    for p, c in (("validation", GREEN), ("test", BLUE)):
        g = calib[calib["period"] == p]
        ax[1, 0].plot(g["forecast"], g["observed"], "o-", color=c, label=p.capitalize())
    ax[1, 0].set(title="Calibration", xlabel="Forecast probability", ylabel="Breaches observed",
                 xlim=(0, 1), ylim=(0, 1.05))
    ax[1, 0].legend(loc="upper left")
    x = np.arange(3)
    for k, (p, c) in enumerate((("validation", GREEN), ("test", BLUE))):
        g = bands[bands["period"] == p]
        b = ax[1, 1].bar(x + (k - .5) * .38, 100 * g["breach_rate"], .36, color=c, label=p.capitalize())
        ax[1, 1].bar_label(b, fmt="%.0f%%", padding=2)
    ax[1, 1].set_xticks(x, ["LOW", "ELEVATED", "HIGH"])
    ax[1, 1].set(title="Breaches that followed, by risk band", ylabel="% of days", ylim=(0, 110))
    ax[1, 1].legend(loc="upper left")
    ax[1, 1].grid(axis="x", visible=False)
    _save(fig, "11_alarm_evaluation.png")
