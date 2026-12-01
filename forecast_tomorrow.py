"""
forecast_tomorrow.py — issue tomorrow's 24-hour forecast, like an operator would.

Run each morning (a GitHub Action does this automatically at 15:30 UTC: 10:30 AM EST / 11:30 AM EDT):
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
from forecast.inputs import fetch_live_inputs, target_date_for
from forecast.issue import Refusal, issue_forecast

LOG_PATH = f"{C.DATA_DIR}/forecast_log.csv"
LATEST_PATH = f"{C.DATA_DIR}/latest_forecast.csv"
BACKTEST_PATH = f"{C.DATA_DIR}/backtest.csv"


def _read_record(path):
    return pd.read_csv(path, index_col="period_utc") if os.path.exists(path) else None


def main():
    api_key = os.environ.get("EIA_API_KEY")
    if not api_key:
        raise RuntimeError("Set the EIA_API_KEY environment variable first.")
    model = joblib.load(f"{C.MODEL_DIR}/bundle.pkl")

    issued_at = pd.Timestamp.now(tz=C.TZ)
    print(f"Fetching inputs for {target_date_for(issued_at).date()}...")
    inputs = fetch_live_inputs(issued_at, model, api_key)

    result = issue_forecast(issued_at, inputs, model,
                            backtest=_read_record(BACKTEST_PATH), log=_read_record(LOG_PATH))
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
