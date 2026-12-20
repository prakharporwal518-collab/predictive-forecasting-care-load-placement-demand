"""Streamlit dashboard: forecasts, model comparison, early warning and scenarios."""
import hmac
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from care_forecast import config  # noqa: E402
from care_forecast.actions import ACTIONS, risk_level, signals  # noqa: E402
from care_forecast.data import load_raw, to_daily  # noqa: E402
from care_forecast.evaluate import ErrorHistory, add_period, precision_recall  # noqa: E402
from care_forecast.forecast import forecast_all, scenario  # noqa: E402
from care_forecast.models import FAMILY, MODEL_ORDER  # noqa: E402
from care_forecast.validation import check_upload  # noqa: E402

BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#9a9890", "#1f2430"
COLORS = dict(zip(MODEL_ORDER, [GREY, "#c9a227", GREEN, BLUE, "#8a5cd1", ORANGE, "#d1487f"]))

st.set_page_config(page_title="Care Load & Placement Demand", page_icon="📈", layout="wide")


# ------------------------------------------------------------------ access control
def require_password():
    """Ask for a password when APP_PASSWORD is set in Streamlit secrets; otherwise stay open.

    The bundled data are public national totals, so the demo is open. Set the secret before
    using the app with any non-public file.
    """
    try:
        expected = str(st.secrets["APP_PASSWORD"])
    except (KeyError, FileNotFoundError):
        return
    if st.session_state.get("signed_in"):
        return
    st.title("Sign in")
    given = st.text_input("Password", type="password")
    if given and hmac.compare_digest(given.encode(), expected.encode()):
        st.session_state["signed_in"] = True
        st.rerun()
    if given:
        st.error("Wrong password.")
    st.stop()


require_password()


# ------------------------------------------------------------------ data
@st.cache_data
def load_outputs():
    o = config.OUTPUTS
    return (pd.read_parquet(o / "backtest.parquet"), pd.read_csv(o / "metrics.csv"),
            pd.read_csv(o / "latest_forecasts.csv", parse_dates=["date"]),
            pd.read_csv(o / "early_warning.csv", parse_dates=["origin"]),
            json.loads((o / "kpis.json").read_text()),
            pd.read_csv(o / "risk_bands.csv"), pd.read_csv(o / "calibration.csv"))


@st.cache_data
def load_daily():
    return to_daily(load_raw(config.RAW_CSV))


# Uploaded data are kept in memory only, for at most 30 minutes, and never written to disk.
@st.cache_data(show_spinner="Re-fitting all models on your file (about 20 seconds)...", ttl=1800, max_entries=3)
def refit(d: pd.DataFrame):
    return forecast_all(d, config.TARGETS)


@st.cache_resource
def history(target, model):
    return ErrorHistory(load_outputs()[0], target, model)


bt, metrics, forecasts, warn_hist, kpis, bands, calibration = load_outputs()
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
    st.caption("Upload daily totals only, never records about individual children. Files are checked, "
               "kept in memory for up to 30 minutes and not saved.")
    if up:
        check = check_upload(io.BytesIO(up.getvalue()))
        for w in check.warnings:
            st.warning(w)
        if check.ok:
            try:
                forecasts, daily = refit(check.data), check.data
                st.success(f"Forecast updated from {int(daily['observed'].sum())} reports.")
            except Exception:
                st.error("The file passed the checks but the models could not be fitted. Showing the original data.")
        else:
            st.error("File not used. Please fix:\n\n" + "\n".join(f"- {e}" for e in check.errors))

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
    threshold, high = (kpis["early_warning_deployed"][k] for k in ("threshold", "high_threshold"))
    risk = risk_level(p, threshold, high)
    box = {"HIGH": st.error, "ELEVATED": st.warning, "LOW": st.success}[risk]
    cross = np.flatnonzero(probs >= threshold)
    msg = (f"**{risk} risk: {p:.0%} chance** that care load exceeds {cap:,} at least once in the next {horizon} days.")
    if len(cross):
        msg += f" The alarm level ({threshold:.0%}) is reached by {days[cross[0]]:%d %b}."
    box(msg)
    a, b = st.columns(2)
    fig = forecast_chart("care_load", 60)
    fig.add_hline(y=cap, line=dict(color=ORANGE, dash="dash"), annotation_text="Capacity")
    a.plotly_chart(style(fig, 360), width="stretch")
    fig = go.Figure(go.Scatter(x=days[:horizon], y=probs, mode="lines", fill="tozeroy", line_color=ORANGE, name="Breach probability"))
    fig.add_hline(y=threshold, line=dict(color=GREY, dash="dash"), annotation_text="Elevated")
    fig.add_hline(y=high, line=dict(color=INK, dash="dot"), annotation_text="High")
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
    b.plotly_chart(style(fig, 360, "Chance of breach by this date"), width="stretch")
    st.subheader("Signals behind the risk, and what to do")
    st.dataframe(signals(daily, load, cap, horizon), hide_index=True, width="stretch")
    st.markdown(f"**Suggested actions at {risk} risk**\n" + "\n".join(f"- {x}" for x in ACTIONS[risk]))
    st.caption("Signals are patterns in the data, not proven causes. Suggestions support a planner's judgement; "
               "they are not automatic decisions.")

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
    with st.expander("Alarm evaluation: confusion matrix, F1, precision-recall, calibration and risk bands"):
        pick = st.radio("Model", ["early_warning", "early_warning_deployed"], horizontal=True, format_func=lambda k: {
            "early_warning": f"{kpis['early_warning']['model']} (chosen on pre-2025 data, fair test)",
            "early_warning_deployed": f"{kpis['early_warning_deployed']['model']} (used live)"}.get(k, k))
        info = kpis[pick]
        t = info["test"]
        m = st.columns(5)
        for col, (lab, v) in zip(m, [("Precision", f"{t['precision']:.0%}"), ("Recall", f"{t['recall']:.0%}"),
                                     ("F1", f"{t['f1']:.2f}"), ("Average precision", f"{t['average_precision']:.2f}"),
                                     ("Brier score", f"{t['brier']:.3f}")]):
            col.metric(lab, v)
        st.caption(f"Brier score: lower is better; a forecast with no skill scores {t['brier_no_skill']:.3f}.")
        a, b = st.columns(2)
        cm = [[t["true_negative"], t["false_positive"]], [t["false_negative"], t["true_positive"]]]
        fig = go.Figure(go.Heatmap(z=cm, x=["No alarm", "Alarm"], y=["No breach", "Breach"], text=cm,
                                   texttemplate="%{text}", textfont_size=20, colorscale="Blues", showscale=False,
                                   zmax=max(map(max, cm)) * 1.6, zmin=0))
        fig.update_yaxes(autorange="reversed")
        a.markdown("**Confusion matrix (days)**")
        a.plotly_chart(style(fig, 300), width="stretch")
        h = warn_hist[(warn_hist["model"] == info["model"]) & (warn_hist["origin"] >= config.TEST_START)]
        curve, _ = precision_recall(h)
        fig = go.Figure(go.Scatter(x=curve["recall"], y=curve["precision"], mode="lines", line_color=BLUE, name="Model"))
        fig.add_hline(y=t["breach_days"] / t["days"], line=dict(color=GREY, dash="dash"), annotation_text="No skill")
        fig.update_xaxes(title="Recall", range=[0, 1.02])
        fig.update_yaxes(range=[0, 1.05])
        b.markdown("**Precision-recall curve**")
        b.plotly_chart(style(fig, 300, "Precision"), width="stretch")
        a, b = st.columns(2)
        fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GREY, dash="dash"), name="Perfect"))
        for per, col in (("validation", GREEN), ("test", BLUE)):
            g = calibration[(calibration["model"] == info["model"]) & (calibration["period"] == per)]
            fig.add_scatter(x=g["forecast"], y=g["observed"], mode="lines+markers", line_color=col, name=per.capitalize())
        fig.update_xaxes(title="Forecast probability", tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")
        a.markdown("**Calibration**")
        a.plotly_chart(style(fig, 300, "Breaches observed"), width="stretch")
        b.markdown("**Do the risk bands hold?** Share of days followed by a breach:")
        g = bands[bands["model"] == info["model"]].pivot(index="band", columns="period", values="breach_rate")
        g = g.loc[["LOW", "ELEVATED", "HIGH"], ["validation", "test"]] * 100
        b.dataframe(g.style.format("{:.0f}%"), width="stretch")
        b.caption(f"LOW is below {info['threshold']:.0%} and HIGH is {info['high_threshold']:.0%} or more. Both limits were "
                  "set on data before 2025, for a 14-day window.")

# ------------------------------------------------------------------ 4 scenarios
with tabs[3]:
    st.info("**These are assumptions, not predicted effects of an action.** The chart shows what care load would be "
            "*if* daily flows changed by the amounts you set. The data cannot show that any policy or intervention "
            "would cause such a change.")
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
- **Privacy.** The file holds national daily totals and no personal data. Uploads are checked, held in memory for up to
  30 minutes and never saved. A password can be switched on with the `APP_PASSWORD` secret.
- **Limits.** The models cannot foresee policy changes. Use them to support planning, not to make decisions about any child.
""")
