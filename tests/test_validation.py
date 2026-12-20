"""Uploaded files: bad input must be refused with a clear message."""
import io

import numpy as np
import pandas as pd
import pytest

from care_forecast import config
from care_forecast.actions import ACTIONS, risk_level, signals
from care_forecast.data import load_raw, to_daily
from care_forecast.validation import check_upload

LOAD = "Children in HHS Care"
OUT = "Children discharged from HHS Care"


@pytest.fixture()
def raw():
    return pd.read_csv(config.RAW_CSV, dtype=str).dropna(how="all").reset_index(drop=True)


def check(df):
    return check_upload(io.StringIO(df.to_csv(index=False)), today="2026-12-20")


def test_official_file_passes():
    res = check_upload(config.RAW_CSV, today="2026-12-20")
    assert res.ok and not res.warnings
    pd.testing.assert_frame_equal(res.data, to_daily(load_raw(config.RAW_CSV)), check_names=False)


@pytest.mark.parametrize("column,value,message", [
    (LOAD, "many", "not a number"), (LOAD, None, "is empty"), (LOAD, "-5", "negative"),
    (LOAD, "250000", "largest plausible"), (OUT, "inf", "not a number"),
    ("Date", "32 Foo 2025", "not readable"), ("Date", "January 5, 2030", "future")])
def test_bad_values_are_refused(raw, column, value, message):
    raw.loc[3, column] = value
    res = check(raw)
    assert not res.ok and any(message in e and "5" in e for e in res.errors)


def test_duplicates(raw):
    same = check(pd.concat([raw, raw.iloc[[0]]]))
    assert same.ok and "duplicate" in same.warnings[0] and same.data["observed"].sum() == 720
    clash = raw.iloc[[0]].copy()
    clash[LOAD] = "2,000"
    assert any("different values" in e for e in check(pd.concat([raw, clash])).errors)


def test_structure(raw):
    assert "Missing columns" in check(raw.drop(columns=LOAD)).errors[0]
    assert "at least" in check(raw.head(20)).errors[0]
    assert "or later" in check(raw.tail(200)).errors[0]
    assert not check_upload(io.BytesIO(b"\x00\xff\xfe")).ok and not check_upload(io.StringIO("")).ok
    res = check(raw.assign(Name="x"))
    assert res.ok and "ignored" in res.warnings[0] and "Name" not in res.data


def test_implausible_jump_is_flagged(raw):
    raw.loc[0, LOAD] = "9,000"
    assert any("typing error" in w for w in check(raw).warnings)


def test_risk_levels_and_actions():
    assert [risk_level(p, .3, .65) for p in (.1, .3, .65)] == ["LOW", "ELEVATED", "HIGH"]
    assert all(ACTIONS.values())


def test_signals_react_to_capacity():
    daily = to_daily(load_raw(config.RAW_CSV))
    f = np.full(config.HORIZON, 2500.0)
    assert signals(daily, f, 2500, 14).iloc[0]["Effect"] == "Raises risk"
    assert signals(daily, f, 4000, 14).iloc[0]["Effect"] == "Lowers risk"
