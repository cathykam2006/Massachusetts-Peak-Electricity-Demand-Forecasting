"""
forecast_tomorrow.py — issue tomorrow's 24-hour forecast, like an operator would.

Run each day after 10 AM ET (a GitHub Action does this automatically; a run before
10 AM issues a provisional forecast that a later run replaces, see forecast/schedule.py):
    export EIA_API_KEY="your_key_here"
    python forecast_tomorrow.py

What it does:
  1. Pulls the last three weeks of ISO-NE demand and the current weather forecast
     (forecast/inputs.py, live adapter).
  2. Issues the forecast: features, prediction, calibration from the backtest and
     the live log, sanity check (forecast/issue.py).
  3. Writes data/dayahead/latest_forecast.csv and the updated forecast_log.csv,
     or exits with an error and leaves both files untouched.

The log is the project's real out-of-sample track record: every forecast is
saved BEFORE the actuals exist, and actuals are filled in on later runs.
"""

import os

import joblib
import pandas as pd

from forecast import config as C
from forecast.data import SourceUnavailable
from forecast.inputs import fetch_live_inputs, target_date_for
from forecast.issue import Refusal, issue_forecast
from forecast.record import ForecastRecord
from forecast.schedule import outage_is_harmless

LOG_PATH = f"{C.DATA_DIR}/forecast_log.csv"
LATEST_PATH = f"{C.DATA_DIR}/latest_forecast.csv"


def main():
    api_key = os.environ.get("EIA_API_KEY")
    if not api_key:
        raise RuntimeError("Set the EIA_API_KEY environment variable first.")
    model = joblib.load(f"{C.MODEL_DIR}/bundle.pkl")

    issued_at = pd.Timestamp.now(tz=C.TZ)
    print(f"Fetching inputs for {target_date_for(issued_at).date()}...")
    try:
        inputs = fetch_live_inputs(issued_at, model, api_key)
    except SourceUnavailable as e:
        if not outage_is_harmless(issued_at, LATEST_PATH):
            raise
        # Shown as a warning on the run page instead of failing the job
        print("::warning::A data source is down, so no new forecast was issued this time. "
              f"A later run will try again. {' '.join(str(e).split())[:200]}")
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write("deferred=true\n")
        return

    result = issue_forecast(issued_at, inputs, model, ForecastRecord.load(C.DATA_DIR))
    print("\n".join(result.notes))
    if isinstance(result, Refusal):
        raise SystemExit(" ".join(result.reasons))

    os.makedirs(C.DATA_DIR, exist_ok=True)
    result.forecast.to_csv(LATEST_PATH)
    result.log.to_csv(LOG_PATH)

    peak = result.forecast
    p = peak.loc[peak["pred"].idxmax()]
    print(f"\nTomorrow's peak: {p['pred']:,.0f} MW "
          f"({p['pred_lo']:,.0f}-{p['pred_hi']:,.0f}) at {p['ts_local']:%H:%M}")
    if peak["iso_forecast_mw"].notna().sum() >= 20:
        print(f"ISO-NE's day-ahead peak forecast: {peak['iso_forecast_mw'].max():,.0f} MW")
    else:
        print("ISO-NE's day-ahead forecast for tomorrow isn't fully posted yet.")


if __name__ == "__main__":
    main()
