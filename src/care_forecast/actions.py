"""Turn the current situation into signals and planning suggestions.

Signals describe what the data show. They are associations, not proven causes, and the
suggestions are prompts for a planner, not automatic decisions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ACTIONS = {
    "LOW": ["Keep normal staffing and review again at the next report."],
    "ELEVATED": ["Confirm how many extra beds and staff could be ready within 14 days.",
                 "Ask shelters to check on-call medical and caseworker cover.",
                 "Review the forecast at every new report until the risk falls."],
    "HIGH": ["Start the surge-staffing plan and reserve additional beds.",
             "Schedule extra medical and caseworker shifts for the forecast breach dates.",
             "Brief program leadership and review the forecast daily."],
}


def risk_level(p: float, elevated: float, high: float) -> str:
    return "HIGH" if p >= high else "ELEVATED" if p >= elevated else "LOW"


def signals(daily: pd.DataFrame, load_forecast, capacity: float, horizon: int) -> pd.DataFrame:
    """What is pushing the risk up or down right now, with a matching suggestion."""
    d = daily[daily["observed"]]
    now, recent, before = d.iloc[-1], d.iloc[-10:], d.iloc[-30:-10]
    trend = now["care_load"] / d["care_load"].iloc[-20] - 1
    head = capacity / now["care_load"] - 1
    intake = recent["transfers"].mean() / max(before["transfers"].mean(), 1) - 1
    out = recent["discharges"].mean() / max(before["discharges"].mean(), 1) - 1
    cbp = recent["cbp_custody"].mean() / max(before["cbp_custody"].mean(), 1) - 1
    change = np.asarray(load_forecast)[horizon - 1] / now["care_load"] - 1

    def mark(x, up):
        return "Raises risk" if x >= up else "Lowers risk" if x <= -up else "Neutral"

    rows = [
        ("Room left below capacity", f"{head:+.1%}", "Raises risk" if head < .05 else "Lowers risk" if head > .10 else "Neutral",
         "Identify extra beds now" if head < .05 else "No action needed"),
        ("Care load, last 20 reports", f"{trend:+.1%}", mark(trend, .02),
         "Plan for continued growth" if trend >= .02 else "Keep monitoring"),
        (f"Forecast change, {horizon} days", f"{change:+.1%}", mark(change, .01),
         "Match staffing to the upper forecast" if change >= .01 else "Keep monitoring"),
        ("Transfers in, last 10 vs previous 20 reports", f"{intake:+.0%}", mark(intake, .15),
         "Prepare intake and medical screening" if intake >= .15 else "Keep monitoring"),
        ("Children in CBP custody, same comparison", f"{cbp:+.0%}", mark(cbp, .15),
         "Expect more transfers soon" if cbp >= .15 else "Keep monitoring"),
        ("Discharges, same comparison", f"{out:+.0%}", "Raises risk" if out <= -.15 else "Lowers risk" if out >= .15 else "Neutral",
         "Check sponsor-placement delays" if out <= -.15 else "Keep monitoring"),
    ]
    return pd.DataFrame(rows, columns=["Signal", "Now", "Effect", "Suggestion"])
