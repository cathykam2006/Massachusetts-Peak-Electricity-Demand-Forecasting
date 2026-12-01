"""Tests for the forecast issue (forecast/issue.py), replaying recorded mornings offline."""

import os

import numpy as np
import pandas as pd
import pytest

from forecast import config as C
from forecast.data import clean_demand
from forecast.issue import IssuedForecast, Refusal, issue_forecast
from forecast.record import ForecastRecord

from conftest import SCENARIOS, TZ, fake_model, local_dates, recorded


# --- One row per real hour, including daylight-saving days ----------------
@pytest.mark.parametrize("name", SCENARIOS)
def test_one_row_per_real_hour_of_tomorrow(name, model):
    day, hours = SCENARIOS[name]
    inputs, issued_at = recorded(name)

    result = issue_forecast(issued_at, inputs, model)

    assert isinstance(result, IssuedForecast), getattr(result, "reasons", None)
    f = result.forecast
    assert len(f) == hours
    assert f.index.is_unique and f["ts_local"].is_unique
    assert (local_dates(f.index) == pd.Timestamp(day)).all()
    assert (f["target_date"] == pd.Timestamp(day)).all()
    assert f.index.min().tz_convert(TZ).hour == 0
    assert f.index.max().tz_convert(TZ).hour == 23


@pytest.mark.parametrize("name", SCENARIOS)
def test_range_brackets_the_forecast(name, model):
    inputs, issued_at = recorded(name)
    f = issue_forecast(issued_at, inputs, model).forecast
    assert (f["pred_lo"] <= f["pred"]).all() and (f["pred"] <= f["pred_hi"]).all()


def test_forecast_is_same_hour_last_week_with_the_fake_model(model):
    """Exact numbers: with no record, calibration is the bundle's zero fallback, so
    the forecast equals the fake model: demand at the same local hour a week earlier."""
    inputs, issued_at = recorded("ordinary_2026_11_06")
    assert clean_demand(inputs.demand_reported).notna().sum() == inputs.demand_reported.notna().sum()

    f = issue_forecast(issued_at, inputs, model).forecast

    by_wall = inputs.demand_reported.copy()
    by_wall.index = by_wall.index.tz_convert(TZ).tz_localize(None)
    by_wall = by_wall[~by_wall.index.duplicated(keep="first")]   # repeated 1 AM on Nov 1
    week_ago = f.index.tz_convert(TZ).tz_localize(None) - pd.Timedelta(days=7)
    np.testing.assert_array_equal(f["pred"].to_numpy(), by_wall.reindex(week_ago).to_numpy())
    assert (f["model_version"] == "test: fake model").all()


def test_issue_reads_no_clock(model):
    """Same inputs and issue time -> identical forecast, whenever the test runs."""
    inputs, issued_at = recorded("ordinary_2026_11_06")
    a = issue_forecast(issued_at, inputs, model).forecast
    b = issue_forecast(issued_at, inputs, model).forecast
    pd.testing.assert_frame_equal(a, b)
    assert (a["issued_at"] == "2026-11-05T10:30-05:00").all()


# --- The forecast record ------------------------------------------------
def _as_read_from_csv(df, tmp_path, name):
    path = tmp_path / name
    df.to_csv(path)
    return pd.read_csv(path, index_col="period_utc")


def test_rerun_replaces_that_days_forecast(model, tmp_path):
    inputs, issued_at = recorded("ordinary_2026_11_06")
    first = issue_forecast(issued_at, inputs, model)
    log = _as_read_from_csv(first.log, tmp_path, "log.csv")

    second = issue_forecast(issued_at + pd.Timedelta(hours=2), inputs, model,
                            ForecastRecord(log=log))

    assert len(second.log) == len(first.log) == 24
    assert second.log.index.is_unique
    assert (second.log["issued_at"] == "2026-11-05T12:30-05:00").all()


def test_backfills_actuals_and_iso_forecast_into_the_log(model, tmp_path):
    inputs, issued_at = recorded("ordinary_2026_11_06")
    past = inputs.demand_reported.index[(local_dates(inputs.demand_reported.index)
                                         == pd.Timestamp("2026-11-02"))]
    log = pd.DataFrame({"target_date": "2026-11-02", C.TARGET: np.nan,
                        "iso_forecast_mw": np.nan}, index=past)
    log.index.name = "period_utc"

    result = issue_forecast(issued_at, inputs, model,
                            ForecastRecord(log=_as_read_from_csv(log, tmp_path, "log.csv")))

    old = result.log.loc[past]
    np.testing.assert_array_equal(old[C.TARGET].to_numpy(),
                                  clean_demand(inputs.demand_reported).reindex(past).to_numpy())
    np.testing.assert_array_equal(old["iso_forecast_mw"].to_numpy(),
                                  inputs.iso_forecast.reindex(past).to_numpy())
    assert len(result.log) == len(past) + 24


def test_calibrates_from_the_backtest_when_there_is_history(model, tmp_path):
    """A record of forecasts that ran 300 MW high -> half of it is taken off."""
    inputs, issued_at = recorded("ordinary_2026_11_06")
    hist_idx = pd.date_range("2026-10-10", "2026-11-04 23:00", freq="h", tz="UTC")
    actual = pd.Series(14_000.0, index=hist_idx)
    bt = pd.DataFrame({C.TARGET: actual, "pred_raw": actual + 300,
                       "pred_lo_raw": actual - 200, "pred_hi_raw": actual + 800,
                       "target_date": local_dates(hist_idx)}, index=hist_idx)
    bt.index.name = "period_utc"
    raw = issue_forecast(issued_at, inputs, model).forecast

    result = issue_forecast(issued_at, inputs, model,
                            ForecastRecord(backtest=_as_read_from_csv(bt, tmp_path, "backtest.csv")))

    assert any("backtest + live history" in n and "bias +150 MW" in n for n in result.notes)
    np.testing.assert_allclose(result.forecast["pred"], raw["pred"] - 150)


# --- When inputs are missing --------------------------------------------
def _blank_tomorrow(weather, day):
    w = weather.copy()
    w.loc[local_dates(w.index) == pd.Timestamp(day)] = np.nan
    return w


def test_refuses_when_tomorrows_weather_is_missing(model):
    inputs, issued_at = recorded("ordinary_2026_11_06")
    inputs.weather = _blank_tomorrow(inputs.weather, "2026-11-06")

    result = issue_forecast(issued_at, inputs, model)

    assert isinstance(result, Refusal)
    assert "Weather forecast missing for 24 of tomorrow's hours" in result.reasons[0]


def test_two_missing_weather_hours_are_tolerated(model):
    inputs, issued_at = recorded("ordinary_2026_11_06")
    tomorrow = inputs.weather.index[local_dates(inputs.weather.index) == pd.Timestamp("2026-11-06")]
    inputs.weather.loc[tomorrow[:2], "temp_c"] = np.nan
    assert isinstance(issue_forecast(issued_at, inputs, model), IssuedForecast)


def test_refuses_an_implausible_forecast():
    inputs, issued_at = recorded("ordinary_2026_11_06")
    result = issue_forecast(issued_at, inputs, fake_model(level=50_000))
    assert isinstance(result, Refusal)
    assert "values outside 6,000-30,000 MW" in result.reasons[0]


def test_one_weather_model_answering_still_issues():
    """Only one model answered, so the model-disagreement columns don't exist."""
    inputs, issued_at = recorded("ordinary_2026_11_06")
    inputs.weather = inputs.weather.drop(columns=["temp_spread", "cloud_spread", "ghi_spread"])
    inputs.weather_models_used = ["gfs_seamless"]
    model = fake_model(extra_features=("temp_spread",))

    result = issue_forecast(issued_at, inputs, model)

    assert isinstance(result, IssuedForecast)
    assert any("forecasting without them: temp_spread" in n for n in result.notes)
    assert result.forecast["wx_temp_spread"].isna().all()   # logged as blank, not dropped
    assert (result.forecast["weather_models_used"] == 1).all()


def test_stale_demand_still_issues_and_says_so(model):
    """EIA stopped updating two days before the issue (as in the Nov 26 outage)."""
    inputs, issued_at = recorded("ordinary_2026_11_06")
    cutoff = issued_at - pd.Timedelta(days=2)
    inputs.demand_reported = inputs.demand_reported[inputs.demand_reported.index <= cutoff]

    result = issue_forecast(issued_at, inputs, model)

    assert isinstance(result, IssuedForecast)
    assert (result.forecast["latest_demand_obs"] == "2026-11-03T10:00-05:00").all()


# --- This morning's weather runs ----------------------------------------
def _fresh(weather, day, warmer_by):
    f = weather.loc[local_dates(weather.index) == pd.Timestamp(day),
                    ["temp_c", "dewpoint_c", "rh_pct", "wind_kmh", "cloud_pct", "ghi_wm2"]].copy()
    f["temp_c"] += warmer_by
    f.attrs["models_used"] = ["gfs_seamless 06z"]
    return f


def test_fresh_weather_replaces_tomorrows_hours(model):
    inputs, issued_at = recorded("ordinary_2026_11_06")
    base = issue_forecast(issued_at, inputs, model).forecast
    inputs.fresh_weather = _fresh(inputs.weather, "2026-11-06", warmer_by=3.0)

    result = issue_forecast(issued_at, inputs, model)

    np.testing.assert_allclose(result.forecast["wx_temp_c"], base["wx_temp_c"] + 3.0)
    assert any("tomorrow's weather: gfs_seamless 06z" in n for n in result.notes)


def test_missing_fresh_weather_falls_back_to_48_hour_weather(model):
    inputs, issued_at = recorded("ordinary_2026_11_06")
    result = issue_forecast(issued_at, inputs, model)
    assert any("fresh weather unavailable" in n for n in result.notes)


def test_models_without_fresh_weather_ignore_it():
    inputs, issued_at = recorded("ordinary_2026_11_06")
    model = fake_model(fresh_weather=False)
    base = issue_forecast(issued_at, inputs, model).forecast
    inputs.fresh_weather = _fresh(inputs.weather, "2026-11-06", warmer_by=3.0)
    pd.testing.assert_frame_equal(issue_forecast(issued_at, inputs, model).forecast, base)


# --- The deployed model (properties only: it is retrained monthly) -------
BUNDLE = os.path.join(os.path.dirname(__file__), "..", C.MODEL_DIR, "bundle.pkl")


@pytest.mark.parametrize("name", SCENARIOS)
def test_deployed_model_issues_a_plausible_forecast(name):
    pytest.importorskip("lightgbm")
    if not os.path.exists(BUNDLE):
        pytest.skip("no deployed model bundle")
    import joblib
    day, hours = SCENARIOS[name]
    inputs, issued_at = recorded(name)

    result = issue_forecast(issued_at, inputs, joblib.load(BUNDLE))

    assert isinstance(result, IssuedForecast), getattr(result, "reasons", None)
    f = result.forecast
    assert len(f) == hours
    assert f["pred"].between(C.DEMAND_MIN_MW, C.DEMAND_MAX_MW).all()
    assert (f["pred_lo"] <= f["pred"]).all() and (f["pred"] <= f["pred_hi"]).all()
