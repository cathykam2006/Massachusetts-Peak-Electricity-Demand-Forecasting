"""
make_fixtures.py — cut recorded forecast-issue inputs out of data/dayahead/hourly.csv.

Each scenario is what the live inputs would have returned at a forecast origin:
  demand.csv   ISO-NE demand as EIA reported it, up to 3 hours before the issue time
  iso.csv      ISO-NE's own day-ahead forecast
  weather.csv  the 48-hour blended weather the deployed model is trained on
  meta.json    the issue time and which weather models the blend used

This morning's weather runs (v5 "fresh" weather) are not archived anywhere, so
scenarios have none; tests add them where needed.

Run from the repo root:  python tests/fixtures/make_fixtures.py
"""

import json
import os

import pandas as pd

SCENARIOS = {
    # Forecasting Sunday Nov 1, 2026: clocks fall back, the day has 25 hours.
    "fall_back_2026_11_01": "2026-10-31 10:30",
    # Forecasting Sunday Mar 8, 2026: clocks spring forward, the day has 23 hours.
    # Stand-in for March 14, 2027, the first spring-forward the live job will see.
    "spring_forward_2026_03_08": "2026-03-07 10:30",
    # An ordinary 24-hour day.
    "ordinary_2026_11_06": "2026-11-05 10:30",
}
TZ = "America/New_York"
HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "..", "..", "data", "dayahead", "hourly.csv")
WEATHER = ["temp_c", "dewpoint_c", "rh_pct", "wind_kmh", "cloud_pct", "ghi_wm2",
           "temp_spread", "cloud_spread", "ghi_spread"]
BLEND = ["gfs_seamless", "ecmwf_ifs025", "icon_seamless", "gem_seamless"]


def main():
    h = pd.read_csv(SOURCE, index_col="period_utc")
    h.index = pd.to_datetime(h.index, utc=True)
    for name, local in SCENARIOS.items():
        issued = pd.Timestamp(local, tz=TZ)
        utc = issued.tz_convert("UTC")
        start = (issued - pd.Timedelta(days=22)).normalize().tz_localize(None).tz_localize("UTC")
        out = os.path.join(HERE, name)
        os.makedirs(out, exist_ok=True)
        d = h.loc[(h.index >= start) & (h.index <= utc - pd.Timedelta(hours=3)), "demand_mw"]
        d.rename("value").to_csv(os.path.join(out, "demand.csv"))
        end = (issued + pd.Timedelta(days=3)).normalize().tz_convert("UTC")
        i = h.loc[(h.index >= start) & (h.index < end), "iso_forecast_mw"]
        i.rename("value").to_csv(os.path.join(out, "iso.csv"))
        w = h.loc[(h.index >= utc.normalize() - pd.Timedelta(days=4)) & (h.index < end), WEATHER]
        w.to_csv(os.path.join(out, "weather.csv"))
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump({"issued_at": issued.isoformat(), "weather_models_used": BLEND}, f, indent=2)
        print(f"{name}: demand {len(d)}h, iso {len(i)}h, weather {len(w)}h")


if __name__ == "__main__":
    main()
