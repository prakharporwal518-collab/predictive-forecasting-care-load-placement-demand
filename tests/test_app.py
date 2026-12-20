"""The dashboard must load and react to its controls without errors."""
from streamlit.testing.v1 import AppTest

from care_forecast import config


def test_dashboard_runs_and_responds():
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception
    before = app.metric[1].value
    app.sidebar.toggle[0].set_value(False).run()
    app.sidebar.slider[0].set_value(28)
    app.sidebar.selectbox[0].set_value("Random forest")
    app.run()
    assert not app.exception and app.metric[1].value != before


def test_password_is_required_only_when_set():
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=120)
    app.secrets["APP_PASSWORD"] = "test-only"
    app.run()
    assert app.title[0].value == "Sign in" and not app.metric
    app.text_input[0].set_value("wrong").run()
    assert app.error and not app.metric
    app.text_input[0].set_value("test-only").run()
    assert not app.exception and app.metric


def test_refit_on_uploaded_file():
    from care_forecast.data import load_raw, to_daily
    from care_forecast.forecast import forecast_all

    daily = to_daily(load_raw(config.RAW_CSV)).loc[:"2025-06-30"]
    fc = forecast_all(daily, ["care_load"])
    assert len(fc) == config.HORIZON and fc.notna().all().all()
