"""Streamlit dashboard: forecasts, model comparison, early warning and scenarios."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from care_forecast import config  # noqa: E402
from care_forecast.data import load_raw, to_daily  # noqa: E402
from care_forecast.evaluate import ErrorHistory, add_period  # noqa: E402
from care_forecast.forecast import forecast_all, scenario  # noqa: E402
from care_forecast.models import FAMILY, MODEL_ORDER  # noqa: E402

BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#9a9890", "#1f2430"
COLORS = dict(zip(MODEL_ORDER, [GREY, "#c9a227", GREEN, BLUE, "#8a5cd1", ORANGE, "#d1487f"]))

st.set_page_config(page_title="Care Load & Placement Demand", page_icon="📈", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def load_outputs():
    o = config.OUTPUTS
    return (pd.read_parquet(o / "backtest.parquet"), pd.read_csv(o / "metrics.csv"),
            pd.read_csv(o / "latest_forecasts.csv", parse_dates=["date"]),
            pd.read_csv(o / "early_warning.csv", parse_dates=["origin"]),
            json.loads((o / "kpis.json").read_text()))


@st.cache_data
def load_daily():
    return to_daily(load_raw(config.RAW_CSV))


@st.cache_data(show_spinner="Re-fitting all models on your file (about 20 seconds)...")
def refit(raw: bytes):
    import io
    d = to_daily(load_raw(io.BytesIO(raw)))
    return d, forecast_all(d, config.TARGETS)


@st.cache_resource
def history(target, model):
    return ErrorHistory(load_outputs()[0], target, model)


bt, metrics, forecasts, warn_hist, kpis = load_outputs()
daily = load_daily()
deployed = kpis["deployed"]

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Controls")
    horizon = st.slider("Forecast horizon (days)", 7, config.HORIZON, 14)
    level = st.select_slider("Confidence interval", [50, 80, 90, 95], 80, format_func=lambda v: f"{v}%") / 100
    use_best = st.toggle("Use recommended models", True,
                         help="Lowest error over 2025 for each series. Turn off to choose a model yourself.")
    manual = st.selectbox("Model", MODEL_ORDER, index=MODEL_ORDER.index("SARIMA"), disabled=use_best)
    st.divider()
    up = st.file_uploader("Update with a newer CSV", type="csv",
                          help="Same columns as the HHS file. All models are re-fitted.")
    if up:
        try:
            daily, forecasts = refit(up.getvalue())
            st.success("Forecast updated from your file.")
        except Exception as exc:
            st.error(f"Could not use this file: {exc}")

model_for = {t: deployed[t] if use_best else manual for t in config.TARGETS}
last = daily.index[daily["observed"]][-1]
now = daily.loc[last]
days = pd.date_range(last + pd.Timedelta(days=1), periods=config.HORIZON)


def fc(target, model=None):
    return forecasts.loc[forecasts["target"] == target, model or model_for[target]].to_numpy()


def band(target):
    return history(target, model_for[target]).interval(last, fc(target), level)


def style(fig, height=400, ytitle=None):
    fig.update_layout(height=height, template="plotly_white", margin=dict(l=10, r=10, t=30, b=10),
                      hovermode="x unified", legend=dict(orientation="h", y=1.08, x=0),
                      yaxis_title=ytitle, font=dict(color=INK))
    return fig


def forecast_chart(target, n_hist=90):
    y, (lo, hi), h = fc(target), band(target), horizon
    hist = daily.loc[daily["observed"], target].iloc[-n_hist:]
    fig = go.Figure()
    fig.add_scatter(x=days[:h], y=hi[:h], mode="lines", line_width=0, showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=days[:h], y=lo[:h], mode="lines", line_width=0, fill="tonexty", fillcolor="rgba(42,120,214,.2)",
                    name=f"{level:.0%} interval", hoverinfo="skip")
    fig.add_scatter(x=hist.index, y=hist, name="Reported", line=dict(color=INK, width=2))
    fig.add_scatter(x=days[:h], y=y[:h], name=f"Forecast ({model_for[target]})", mode="lines",
                    line=dict(color=BLUE, width=3), hovertemplate="%{y:,.0f}")
    return fig


# ------------------------------------------------------------------ header
st.title("Predictive Forecasting of Care Load & Placement Demand")
st.caption(f"Unaccompanied Children Program · last report {last:%d %b %Y} · "
           f"forecast to {days[horizon-1]:%d %b %Y}")

load, trans, disc = fc("care_load"), fc("transfers"), fc("discharges")
c = st.columns(4)
c[0].metric("In HHS care now", f"{now['care_load']:,.0f}")
c[1].metric(f"Expected in {horizon} days", f"{load[horizon-1]:,.0f}",
            f"{load[horizon-1]-now['care_load']:+,.0f}", delta_color="inverse")
c[2].metric("Expected discharges / day", f"{disc[:horizon].mean():.1f}")
c[3].metric("Net pressure / day", f"{(trans-disc)[:horizon].mean():+.1f}",
            help="Forecast transfers in minus discharges out. Positive means intake exceeds exits. "
                 "Care load can still rise when this is negative: the published flows miss some movements.")

tabs = st.tabs(["Care load", "Discharge demand", "Early warning", "Scenarios", "Model comparison", "Data & method"])

# ------------------------------------------------------------------ 1 care load
with tabs[0]:
    st.plotly_chart(style(forecast_chart("care_load"), 430, "Children in care"), width="stretch")
    lo, hi = band("care_load")
    st.markdown(f"In **{horizon} days** the forecast is **{load[horizon-1]:,.0f}** children, with a {level:.0%} "
                f"interval of **{lo[horizon-1]:,.0f} to {hi[horizon-1]:,.0f}**.")
    table = pd.DataFrame({"Date": days.strftime("%a %d %b %Y"), "Care load": load, "Low": lo, "High": hi,
                          "Transfers in": trans, "Discharges": disc, "Net pressure": trans - disc}).iloc[:horizon]
    with st.expander("Day-by-day table"):
        st.dataframe(table.round(1), hide_index=True, width="stretch")
    st.download_button("Download forecast (CSV)", table.round(1).to_csv(index=False), "care_load_forecast.csv")

# ------------------------------------------------------------------ 2 discharges
with tabs[1]:
    a, b = st.columns(2)
    a.subheader("Discharges per day")
    a.plotly_chart(style(forecast_chart("discharges"), 360), width="stretch")
    b.subheader("Transfers in per day")
    b.plotly_chart(style(forecast_chart("transfers"), 360), width="stretch")
    st.subheader("Expected imbalance: transfers minus discharges")
    net = (trans - disc)[:horizon]
    fig = go.Figure(go.Bar(x=days[:horizon], y=net, marker_color=np.where(net > 0, ORANGE, GREEN)))
    st.plotly_chart(style(fig, 280, "Children per day"), width="stretch")
    st.caption("Orange: intake exceeds exits. Green: exits exceed intake. Daily flows are now very small "
               "(about 10 a day), so single-day values are noisy; read them as weekly totals. The published "
               "flows also do not add up exactly to changes in care load (see Data & method).")

# ------------------------------------------------------------------ 3 early warning
with tabs[2]:
    default_cap = int(round(config.CAPACITY_FACTOR * daily["care_load"].iloc[-28:].mean(), -1))
    cap = st.number_input("Staffed capacity (children)", 100, 20000, default_cap, 50,
                          help="Default: 105% of the last 28-day average. Enter your real staffed-bed figure.")
    probs = history("care_load", model_for["care_load"]).breach_probability(
        last, load, cap, window=horizon, cumulative=True)
    p = probs[-1]
    threshold = kpis["early_warning_deployed"]["threshold"]
    state = ("HIGH", st.error) if p >= 2 * threshold else ("ELEVATED", st.warning) if p >= threshold else ("LOW", st.success)
    cross = np.flatnonzero(probs >= threshold)
    msg = (f"**{state[0]} risk: {p:.0%} chance** that care load exceeds {cap:,} at least once in the next {horizon} days.")
    if len(cross):
        msg += f" The alarm level ({threshold:.0%}) is reached by {days[cross[0]]:%d %b}."
    state[1](msg)
    a, b = st.columns(2)
    fig = forecast_chart("care_load", 60)
    fig.add_hline(y=cap, line=dict(color=ORANGE, dash="dash"), annotation_text="Capacity")
    a.plotly_chart(style(fig, 360), width="stretch")
    fig = go.Figure(go.Scatter(x=days[:horizon], y=probs, mode="lines", fill="tozeroy", line_color=ORANGE, name="Breach probability"))
    fig.add_hline(y=threshold, line=dict(color=GREY, dash="dash"), annotation_text="Alarm level")
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
    b.plotly_chart(style(fig, 360, "Chance of breach by this date"), width="stretch")
    s, t = kpis["surge_lead_time_days"], kpis["early_warning"]["test"]
    st.subheader("How good were the alarms on unseen 2025 data?")
    m = st.columns(4)
    m[0].metric("Surge episodes warned", f"{s['test_warned']} of {s['test_episodes']}")
    m[1].metric("Average lead time", f"{s['test_mean']:.0f} days")
    m[2].metric("Alarms that were right", f"{t['precision']:.0%}")
    m[3].metric("Breach days caught", f"{t['recall']:.0%}")
    st.caption("Tested with a 14-day window, a capacity line of 105% of the trailing 28-day average, and the model and "
               "alarm level fixed on 2024 data. Only three separate episodes occurred in 2025, so treat "
               "the lead time as indicative.")

# ------------------------------------------------------------------ 4 scenarios
with tabs[3]:
    st.markdown("Compare two what-if cases with the baseline forecast.")
    cols = st.columns(2)
    cases = {}
    for col, name, d_in, d_out in [(cols[0], "Scenario A", 200, 0), (cols[1], "Scenario B", 200, 100)]:
        with col.container(border=True):
            st.markdown(f"**{name}**")
            i = st.slider("Change in transfers in", -100, 1000, d_in, 25, format="%d%%", key=name + "i")
            o = st.slider("Change in discharges", -100, 500, d_out, 25, format="%d%%", key=name + "o")
            cases[name] = scenario(load, trans, disc, i / 100, o / 100)
    fig = go.Figure()
    fig.add_scatter(x=days[:horizon], y=load[:horizon], mode="lines", name="Baseline", line=dict(color=INK, width=3))
    for (name, y), col in zip(cases.items(), [ORANGE, BLUE]):
        fig.add_scatter(x=days[:horizon], y=y[:horizon], mode="lines", name=name, line=dict(color=col, width=3))
    fig.add_hline(y=cap, line=dict(color=GREY, dash="dash"), annotation_text="Capacity")
    st.plotly_chart(style(fig, 400, "Children in care"), width="stretch")
    rows = [{"Case": n, f"Load in {horizon} days": y[horizon-1], "vs baseline": y[horizon-1] - load[horizon-1],
             "Days above capacity": int((y[:horizon] > cap).sum())} for n, y in {"Baseline": load, **cases}.items()]
    st.dataframe(pd.DataFrame(rows).round(0), hide_index=True, width="stretch")
    st.caption("Changes phase in over 7 days. Because daily flows are small today, large percentages are realistic: "
               "in 2024 transfers averaged about 200 a day, roughly 20 times the current level.")

# ------------------------------------------------------------------ 5 models
with tabs[4]:
    a, b, cc = st.columns(3)
    tgt = a.selectbox("Series", list(config.TARGETS), format_func=lambda k: config.TARGETS.get(k, k))
    PERIODS = {"test": "Test: 2025 (unseen)", "validation": "Validation: Nov 2023 - Dec 2024",
               "shock": "Shock: made in Dec 2024 for Jan 2025"}
    per = b.selectbox("Period", list(PERIODS), format_func=lambda k: PERIODS.get(k, k))
    bucket = cc.selectbox("Horizon", ["all", *config.HORIZON_BUCKETS])
    q = metrics.query("target==@tgt and period==@per and horizon==@bucket").set_index("model")
    view = q[["MAE", "RMSE", "MAPE", "WAPE", "skill_vs_naive_%"]].rename(
        columns={"skill_vs_naive_%": "Better than naive (%)", "MAPE": "MAPE (%)", "WAPE": "WAPE (%)"})
    view.insert(0, "Family", view.index.map(FAMILY))
    st.dataframe(view.style.format(precision=1).highlight_min(subset=["MAE", "RMSE"], color="#d5e6fa"), width="stretch")
    a, b = st.columns(2)
    d = add_period(bt[bt["observed"] & (bt["target"] == tgt)])
    d = d[d["period"] == per]
    picks = a.multiselect("Models to plot", MODEL_ORDER, ["Naive persistence", "Exponential smoothing", "SARIMA"])
    fig = go.Figure()
    for mdl in picks:
        e = (d[mdl] - d["actual"]).abs().groupby(d["horizon"]).mean()
        fig.add_scatter(x=e.index, y=e, name=mdl, line_color=COLORS[mdl])
    fig.update_xaxes(title="Days ahead")
    a.plotly_chart(style(fig, 360, "Mean absolute error"), width="stretch")
    hh = b.slider("Replay past forecasts made this many days ahead", 1, config.HORIZON, 7)
    s = bt[bt["observed"] & (bt["target"] == tgt) & (bt["horizon"] == hh)]
    fig = go.Figure(go.Scatter(x=s["date"], y=s["actual"], name="Actual", line_color=INK))
    for mdl in picks:
        fig.add_scatter(x=s["date"], y=s[mdl], name=mdl, line=dict(color=COLORS[mdl], width=1.3))
    b.plotly_chart(style(fig, 360), width="stretch")
    st.caption("MAPE is unreliable for daily flows because 2025 counts are close to zero; use MAE or WAPE there.")

# ------------------------------------------------------------------ 6 data
with tabs[5]:
    cols = st.multiselect("Series to show", ["care_load", "transfers", "discharges", "cbp_custody", "apprehended"], ["care_load"])
    fig = go.Figure()
    for k, col in zip(cols, [BLUE, ORANGE, GREEN, GREY, INK]):
        s = daily.loc[daily["observed"], k]
        fig.add_scatter(x=s.index, y=s, name=k, line_color=col)
    st.plotly_chart(style(fig, 360), width="stretch")
    st.markdown("""
- **Data.** 720 daily reports from 12 Jan 2023 to 21 Dec 2025. Saturdays are never reported and Fridays almost never.
- **Missing days** are interpolated to build lag features, but are never trained on or scored.
- **Testing.** Walk-forward: every forecast uses only what was known that day. Models were chosen on data before 2025 and tested on 2025.
- **Intervals** come from each model's own recent forecast errors. In the first half of 2025 the 80% interval for care load
  held only about 70% of outcomes, because the system changed faster than past errors suggested.
- **Flows do not fully explain the load.** Between consecutive reports, care load rises even when recorded discharges exceed
  transfers, so the file does not capture every movement. Care load is therefore forecast directly.
- **Limits.** The models cannot foresee policy changes. Use them to support planning, not to make decisions about any child.
""")
