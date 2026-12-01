"""
inputs.py — the raw inputs a forecast issue needs, from the live APIs or from a
recording.

Both adapters return the same `Inputs`, so `issue.issue_forecast` cannot tell
whether it is running at 10:30 AM against EIA and Open-Meteo or in a test
replaying the night the clocks fell back.

  fetch_live_inputs(issued_at, model, api_key)  ->  Inputs   (network)
  load_recorded_inputs(folder)                  ->  Inputs, issued_at
"""

import json
import os
from dataclasses import dataclass, field

import pandas as pd

from . import config as C
from .data import pull_eia_series, pull_fresh_weather, pull_weather_live


@dataclass
class Inputs:
    """Everything fetched for one forecast issue. All indexes are tz-aware UTC.

    demand_reported:  ISO-NE hourly demand as EIA reported it, before cleaning
    iso_forecast:     ISO-NE's own day-ahead forecast (only partly posted at issue time)
    weather:          weather the deployed model was trained on (fixed 48-hour lead)
    weather_models_used: which weather models answered for `weather`
    fresh_weather:    tomorrow's weather from this morning's runs, or None if the
                      model doesn't use it or no run was available
    """
    demand_reported: pd.Series
    iso_forecast: pd.Series
    weather: pd.DataFrame
    weather_models_used: list = field(default_factory=list)
    fresh_weather: pd.DataFrame | None = None


def target_date_for(issued_at):
    """The day a forecast issued at `issued_at` is for: tomorrow, local time (tz-naive)."""
    return (issued_at + pd.Timedelta(days=1)).normalize().tz_localize(None)


def fetch_live_inputs(issued_at, model, api_key):
    """Pull today's inputs from EIA and Open-Meteo for the deployed `model` bundle."""
    start = (issued_at - pd.Timedelta(days=22)).strftime("%Y-%m-%d")
    end = (issued_at + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    demand = pull_eia_series("D", start, end, api_key)
    iso = pull_eia_series("DF", start, end, api_key)
    # Weather exactly as the deployed model was trained on: v4+ bundles record a
    # fixed lead (only weather known by 10 AM the day before); older ones used the
    # newest run at whatever time the job happened to start.
    wx = pull_weather_live(past_days=4, forecast_days=3,
                           models=model.get("weather_models"), lead=model.get("weather_lead"))
    # v5+: tomorrow's hours use this morning's runs (published before ISO-NE's
    # 10 AM deadline) when available.
    fresh = pull_fresh_weather(target_date_for(issued_at)) if model.get("fresh_weather") else None
    return Inputs(demand_reported=demand, iso_forecast=iso, weather=wx,
                  weather_models_used=list(wx.attrs.get("models_used", [])),
                  fresh_weather=fresh)


def _utc_csv(path):
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def load_recorded_inputs(folder):
    """Read a recorded scenario (see tests/fixtures/make_fixtures.py).

    Returns (Inputs, issued_at). The folder holds demand.csv, iso.csv and
    weather.csv, optionally fresh_weather.csv, and meta.json with the issue time.
    """
    with open(os.path.join(folder, "meta.json")) as f:
        meta = json.load(f)
    fresh_path = os.path.join(folder, "fresh_weather.csv")
    inputs = Inputs(
        demand_reported=_utc_csv(os.path.join(folder, "demand.csv"))["value"],
        iso_forecast=_utc_csv(os.path.join(folder, "iso.csv"))["value"],
        weather=_utc_csv(os.path.join(folder, "weather.csv")),
        weather_models_used=list(meta.get("weather_models_used", [])),
        fresh_weather=_utc_csv(fresh_path) if os.path.exists(fresh_path) else None,
    )
    return inputs, pd.Timestamp(meta["issued_at"]).tz_convert(C.TZ)
