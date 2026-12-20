"""Checks for the mistakes that most often ruin a forecasting project."""
import io

import numpy as np
import pandas as pd
import pytest

from care_forecast import config, evaluate as ev
from care_forecast.data import load_raw, to_daily
from care_forecast.features import supervised
from care_forecast.forecast import scenario
from care_forecast.models import (ExponentialSmoothing, GradientBoosting, MovingAverage,
                                  Persistence, RandomForest, Sarima)


@pytest.fixture(scope="module")
def daily():
    return to_daily(load_raw(config.RAW_CSV))


def test_raw_file_is_cleaned():
    df = load_raw(config.RAW_CSV)
    assert len(df) == 720 and df.notna().all().all()
    assert df.index.is_monotonic_increasing and df["care_load"].max() == 11516


def test_bad_file_is_rejected():
    with pytest.raises(ValueError, match="missing required columns"):
        load_raw(io.StringIO("Date,x\n2024-01-01,3"))


def test_daily_calendar_is_continuous_and_masked(daily):
    assert (daily.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    assert daily["observed"].sum() == 720 and daily.notna().all().all()


def _corrupt_future(daily, origin):
    bad = daily.copy()
    cols = list(config.TARGETS) + ["apprehended", "cbp_custody"]
    bad.loc[bad.index > origin, cols] = 99999.0
    return bad


def test_features_do_not_see_the_future(daily):
    o = pd.DatetimeIndex(["2024-06-03"])
    a = supervised(daily, "care_load", o).filter(regex="^[^_]")
    b = supervised(_corrupt_future(daily, o[0]), "care_load", o).filter(regex="^[^_]")
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("cls", [Persistence, MovingAverage, ExponentialSmoothing, Sarima,
                                 RandomForest, GradientBoosting])
def test_predictions_do_not_see_the_future(daily, cls):
    o = pd.DatetimeIndex(["2023-12-04"])
    m = cls().fit(daily.loc[:o[0]], "discharges")
    a = m.predict(daily, "discharges", o)
    b = m.predict(_corrupt_future(daily, o[0]), "discharges", o)
    assert a.shape == (1, config.HORIZON) and (a >= 0).all()
    np.testing.assert_allclose(a, b)


def test_backtest_errors_are_used_only_once_known():
    bt = pd.read_parquet(config.OUTPUTS / "backtest.parquet")
    eh = ev.ErrorHistory(bt, "care_load", "SARIMA")
    asof = pd.Timestamp("2025-03-03")
    assert (eh.origins[eh._known(asof, 14)] + pd.Timedelta(days=14) <= asof).all()


def test_periods_never_overlap():
    bt = ev.add_period(pd.read_parquet(config.OUTPUTS / "backtest.parquet"))
    cut = pd.Timestamp(config.TEST_START)
    assert bt.loc[bt["period"] == "validation", "date"].max() < cut
    assert bt.loc[bt["period"] == "test", "origin"].min() >= cut


def test_metrics_by_hand():
    s = ev.score([100, 200], [110, 180])
    assert s["MAE"] == 15 and s["MAPE"] == pytest.approx(10) and s["WAPE"] == pytest.approx(10)


def test_scenario_arithmetic():
    base, tr, dis = np.full(5, 1000.0), np.full(5, 10.0), np.full(5, 20.0)
    np.testing.assert_allclose(scenario(base, tr, dis), base)
    out = scenario(base, tr, dis, intake_change=1.0, ramp_days=1)
    np.testing.assert_allclose(out, 1000 + 10 * np.arange(1, 6))
    assert (scenario(base, tr, dis, discharge_change=.5, ramp_days=1) < base).all()
