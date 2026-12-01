"""
issue.py — issue tomorrow's 24-hour forecast from inputs that are already in hand.

    issue_forecast(issued_at, inputs, model, backtest, log) -> IssuedForecast | Refusal

This is everything forecast_tomorrow.py used to do between "fetch" and "write":
clean demand, swap in this morning's weather, build the hourly grid across
daylight-saving changes, decide what to do about missing inputs, predict,
calibrate from the backtest and the live log, fill in actuals that have arrived,
stamp the model version, and refuse rather than publish a broken forecast.

It reads no files, calls no APIs and never asks the clock, so a test can replay
any morning (see forecast/inputs.py for the live and recorded adapters).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .calibration import apply_calibration, calibration_state
from .data import clean_demand
from .features import build_features
from .inputs import target_date_for
from .models import predict

CALIBRATION_COLS = [C.TARGET, "pred_raw", "pred_lo_raw", "pred_hi_raw", "target_date"]


@dataclass
class IssuedForecast:
    """A forecast ready to publish.

    forecast: tomorrow's hours (23, 24 or 25 of them), indexed by period_utc
    log:      the forecast record with this forecast added (a re-run replaces
              that day's earlier forecast) and newly arrived actuals filled in
    notes:    what happened along the way, for the job's console output
    """
    target_date: pd.Timestamp
    forecast: pd.DataFrame
    log: pd.DataFrame
    notes: list = field(default_factory=list)


@dataclass
class Refusal:
    """Nothing should be published today. `reasons` says why."""
    target_date: pd.Timestamp
    reasons: list
    notes: list = field(default_factory=list)


def _parse_record(df):
    """A forecast-record frame as read from CSV (index period_utc) -> typed."""
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df["target_date"] = pd.to_datetime(df["target_date"])
    return df


def issue_forecast(issued_at, inputs, model, backtest=None, log=None):
    """
    issued_at: tz-aware time of issue (the forecast is for the next local day)
    inputs:    forecast.inputs.Inputs
    model:     the deployed model bundle (dict loaded from models/dayahead/bundle.pkl)
    backtest:  backtest.csv as read (index period_utc), or None
    log:       forecast_log.csv as read (index period_utc), or None
    """
    now_local = issued_at.tz_convert(C.TZ)
    tomorrow = target_date_for(now_local)
    notes = [f"Issuing forecast for {tomorrow.date()} at {now_local:%Y-%m-%d %H:%M %Z}"]

    # 1. Inputs -----------------------------------------------------------
    demand = clean_demand(inputs.demand_reported)
    iso_df = inputs.iso_forecast
    wx = inputs.weather.copy()
    notes.append(f"  weather: {model.get('weather_lead') or 'newest run (pre-v4 model)'}")
    if model.get("fresh_weather"):
        fresh = inputs.fresh_weather
        if fresh is None:
            notes.append("  fresh weather unavailable; using the 48-hour weather for tomorrow")
        else:
            cols = [c for c in fresh.columns if c in wx.columns]
            idx = fresh.index.intersection(wx.index)
            wx.loc[idx, cols] = fresh.loc[idx, cols].values
            used = fresh.attrs.get("models_used")
            if used:
                notes.append(f"  tomorrow's weather: {', '.join(used)}")
    notes.append(f"  latest demand observation: "
                 f"{demand.last_valid_index().tz_convert(C.TZ):%Y-%m-%d %H:%M}")

    # Hourly grid running through the end of tomorrow (local).
    # End the grid at local midnight two days out. Midnight always exists exactly
    # once in New England, unlike 1-2 AM on the night clocks fall back (which
    # crashed the Oct 30, 2026 run forecasting the day before Nov 1).
    grid_end = (tomorrow + pd.Timedelta(days=2)).tz_localize(C.TZ).tz_convert("UTC")
    grid = pd.date_range(demand.index.min(), grid_end, freq="h", tz="UTC")
    hourly = pd.DataFrame({C.TARGET: demand.reindex(grid)}, index=grid)
    hourly["iso_forecast_mw"] = iso_df.reindex(grid)
    hourly = hourly.join(wx, how="left")

    # 2. Features + raw prediction ---------------------------------------
    feat = build_features(hourly)
    tom = feat[feat["target_date"] == tomorrow].copy()
    missing_wx = int(tom["temp_c"].isna().sum()) if "temp_c" in tom else len(tom)
    if missing_wx > 2:
        return Refusal(tomorrow, [f"Weather forecast missing for {missing_wx} of tomorrow's hours; "
                                  "nothing was saved. A later run will try again."], notes)
    # If an input is unavailable (e.g. only one weather model answered, so there is
    # no model-disagreement column), forecast with it blank rather than crash; the
    # model handles blanks, and the log records what was missing.
    absent = [c for c in model["feature_cols"] if c not in tom.columns]
    if absent:
        notes.append(f"  WARNING: inputs unavailable today, forecasting without them: {', '.join(absent)}")
        tom = tom.reindex(columns=list(tom.columns) + absent)
    missing = tom[model["feature_cols"]].isna().mean()
    if (missing > 0).any():
        notes.append("  note — features with missing values (model handles NaN):\n"
                     + missing[missing > 0].round(2).to_string())
    raw = predict(model["models"], tom[model["feature_cols"]])
    raw = raw.rename(columns={"pred": "pred_raw", "pred_lo": "pred_lo_raw",
                              "pred_hi": "pred_hi_raw"})

    # 3. Calibration ----------------------------------------------------
    # Errors from the backtest and the live log form one continuous history, so the
    # bias and interval corrections work from the first live day instead of waiting
    # a week for enough scored days. Live days override backtest days if both exist.
    log = _parse_record(log)
    if not log.empty:
        # Fill in actuals that have arrived since earlier runs
        log[C.TARGET] = demand.reindex(log.index).combine_first(log.get(C.TARGET))
        # Refresh ISO-NE's forecast: it is only partly posted when ours is issued
        log["iso_forecast_mw"] = iso_df.reindex(log.index).combine_first(log.get("iso_forecast_mw"))
    hist = []
    bt = _parse_record(backtest)
    if not bt.empty and set(CALIBRATION_COLS) <= set(bt.columns):
        hist.append(bt[CALIBRATION_COLS])
    if not log.empty and set(CALIBRATION_COLS) <= set(log.columns):
        hist.append(log[CALIBRATION_COLS])
    if hist:
        h = pd.concat(hist)
        h = h[~h.index.duplicated(keep="last")].sort_index()
        bias, q = calibration_state(h, tomorrow)
        source = "backtest + live history"
    else:
        bias, q = 0.0, 0.0
    if (bias, q) == (0.0, 0.0):
        fb = model["fallback_calibration"]
        bias, q, source = fb["bias"], fb["q"], "backtest fallback"
    notes.append(f"  calibration ({source}): bias {bias:+.0f} MW, interval adj {q:+.0f} MW")

    out = apply_calibration(
        tom[["ts_local", "target_date", "iso_forecast_mw"]].join(raw), bias, q)
    out["issued_at"] = now_local.isoformat(timespec="minutes")
    out["models_trained_through"] = model["trained_through"]
    # Which method made this forecast (bundles from before versioning were the
    # blend + peak model if they carry weather_models, else the earlier model)
    out["model_version"] = model.get("model_version") or (
        C.MODEL_VERSION if model.get("weather_models") else "v2: single weather model")
    # Keep the weather inputs this forecast used, so live misses can be traced
    # to the weather forecast versus the model
    for c in ["temp_c", "cloud_pct", "ghi_wm2", "temp_spread", "cloud_spread", "ghi_spread"]:
        if c in tom.columns:
            out[f"wx_{c}"] = tom[c]
    out[C.TARGET] = np.nan
    out.index.name = "period_utc"

    # What this forecast was built from, so a weak day can be traced afterwards
    out["weather_models_used"] = len(inputs.weather_models_used) or np.nan
    out["latest_demand_obs"] = demand.last_valid_index().tz_convert(C.TZ).isoformat(timespec="minutes")

    # Sanity check BEFORE publishing: a broken forecast is worse than none, because
    # the app would show it as real.
    problems = []
    if len(out) < 23:
        problems.append(f"only {len(out)} hours")
    if out[["pred", "pred_lo", "pred_hi"]].isna().any().any():
        problems.append("blank values")
    elif not out["pred"].between(C.DEMAND_MIN_MW, C.DEMAND_MAX_MW).all():
        problems.append(f"values outside {C.DEMAND_MIN_MW:,}-{C.DEMAND_MAX_MW:,} MW")
    if problems:
        return Refusal(tomorrow, ["Forecast failed its sanity check (" + "; ".join(problems) +
                                  "). Nothing was saved."], notes)

    # 4. The updated record ----------------------------------------------
    new_log = out
    if not log.empty:
        log = log[~log.index.isin(out.index)]   # a re-run replaces that day's forecast
        new_log = pd.concat([log, out]).sort_index()
    return IssuedForecast(tomorrow, out, new_log, notes)
