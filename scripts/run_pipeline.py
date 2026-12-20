"""Reproduce every number, table and figure in the project.

    python scripts/run_pipeline.py            full run (about 4 minutes on 2 cores)
    python scripts/run_pipeline.py --reuse    keep the saved backtest, redo the rest
"""
import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from care_forecast import config, evaluate as ev, plots  # noqa: E402
from care_forecast.backtest import walk_forward  # noqa: E402
from care_forecast.data import load_raw, to_daily  # noqa: E402
from care_forecast.forecast import forecast_all  # noqa: E402
from care_forecast.models import GradientBoosting  # noqa: E402


def importance(daily, target):
    m = GradientBoosting().fit(daily, target)
    return pd.DataFrame({"target": target, "feature": m.features_,
                         "importance": m.model_.feature_importances_})


def main(reuse: bool):
    out = config.OUTPUTS
    out.mkdir(exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)

    reported = load_raw(config.RAW_CSV)
    daily = to_daily(reported)
    daily.round(2).to_csv(config.PROCESSED_CSV)
    print(f"{len(reported)} reported days, {len(daily)} calendar days")

    bt_file = out / "backtest.parquet"
    if reuse and bt_file.exists():
        bt = pd.read_parquet(bt_file)
    else:
        print("Walk-forward backtest ...")
        with ProcessPoolExecutor(2) as pool:
            jobs = [pool.submit(walk_forward, daily, t, verbose=True) for t in config.TARGETS]
            bt = pd.concat([j.result() for j in jobs], ignore_index=True)
        bt.to_parquet(bt_file, index=False)

    # 1. accuracy + selection
    metrics = ev.metrics_table(bt)
    metrics.round(3).to_csv(out / "metrics.csv", index=False)
    selected, deployed = ev.select(metrics, "validation"), ev.select(metrics, "test")
    dm = [ev.dm_test(bt, t, m, horizons=h) for t in config.TARGETS
          for m in dict.fromkeys([selected[t], deployed[t]]) for h in [(1, 7), (1, config.HORIZON)]]
    pd.DataFrame(dm).round(4).to_csv(out / "significance.csv", index=False)

    # 2. intervals
    cov = pd.concat([ev.interval_coverage(bt, t, m) for t in config.TARGETS
                     for m in dict.fromkeys([selected[t], deployed[t]])])
    cov.round(3).to_csv(out / "interval_coverage.csv", index=False)

    # 3. early warning: alarm threshold tuned on validation only
    def warn(model):
        w = ev.warning_history(bt, daily, model, config.CAPACITY_FACTOR)
        cut = pd.Timestamp(config.TEST_START)
        val = w[w["origin"] < cut - pd.Timedelta(days=config.WARNING_WINDOW)]
        test = w[w["origin"] >= cut]
        grid = [ev.warning_scores(val, t) for t in np.arange(0.1, 0.91, 0.05).round(2)]
        th = max(grid, key=lambda r: r["f1"])["threshold"]
        high = ev.high_risk_cutoff(val, th)
        lead = ev.lead_times(w, th)
        lead["period"] = np.where(lead["episode_start"] >= cut, "test", "validation")
        info = {"model": model, "threshold": float(th), "high_threshold": high}
        for name, part in (("validation", val), ("test", test)):
            info[name] = {**ev.warning_scores(part, th), **ev.confusion(part, th),
                          "average_precision": ev.precision_recall(part)[1]}
        bands = pd.concat([ev.risk_bands(part, th, high).assign(period=name)
                           for name, part in (("validation", val), ("test", test))])
        calib = pd.concat([ev.reliability(part).assign(period=name)
                           for name, part in (("validation", val), ("test", test))])
        return w.assign(model=model), lead, info, bands.assign(model=model), calib.assign(model=model)

    w, lead, warning, bands, calib = warn(selected["care_load"])
    w2, _, warning_dep, bands2, calib2 = warn(deployed["care_load"])
    pd.concat([w, w2]).round(4).to_csv(out / "early_warning.csv", index=False)
    pd.concat([bands, bands2]).round(3).to_csv(out / "risk_bands.csv", index=False)
    pd.concat([calib, calib2]).round(3).to_csv(out / "calibration.csv", index=False)
    lead.to_csv(out / "surge_episodes.csv", index=False)

    # 4. live forecasts
    fc = forecast_all(daily, config.TARGETS)
    fc.round(2).to_csv(out / "latest_forecasts.csv", index=False)
    imp = pd.concat([importance(daily, t) for t in config.TARGETS])
    imp.round(4).to_csv(out / "feature_importance.csv", index=False)

    # 5. KPIs named in the brief
    def row(t, m, period="test", h="all"):
        q = metrics.query("target==@t and model==@m and period==@period and horizon==@h")
        return q.iloc[0]

    kpi = {"selected_on_validation": selected, "deployed": deployed, "early_warning": warning,
           "early_warning_deployed": warning_dep, "targets": {}}
    for t in config.TARGETS:
        kpi["targets"][t] = {}
        for m in dict.fromkeys([selected[t], deployed[t]]):
            r = row(t, m)
            kpi["targets"][t][m] = {
                "forecast_accuracy_%": 100 - r["WAPE"], "MAE": r["MAE"], "RMSE": r["RMSE"],
                "MAPE": r["MAPE"], "skill_vs_naive_%": r["skill_vs_naive_%"],
                "stability_index": ev.stability_index(bt, t, m),
                "robustness": ev.robustness(bt, t, m)}
    tl = lead[lead["period"] == "test"]
    kpi["surge_lead_time_days"] = {"test_episodes": len(tl), "test_warned": int(tl["warned"].sum()),
                                   "test_mean": float(tl.loc[tl["warned"], "lead_days"].mean()),
                                   "all_episodes": len(lead), "all_warned": int(lead["warned"].sum()),
                                   "all_mean": float(lead.loc[lead["warned"], "lead_days"].mean())}
    (out / "kpis.json").write_text(json.dumps(kpi, indent=2, default=lambda v: round(float(v), 4)))

    plots.make_all(reported, daily, bt, metrics, fc, w, warning, imp, cov, selected, deployed)
    plots.alarm_evaluation(w[w["origin"] >= config.TEST_START], warning, bands, calib)
    print("Validation choice:", selected, "\nDeployed:", deployed, "\nAll outputs written.")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--reuse", action="store_true")
    main(a.parse_args().reuse)
