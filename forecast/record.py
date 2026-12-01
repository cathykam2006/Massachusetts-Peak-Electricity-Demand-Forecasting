"""
record.py — the forecast record: every forecast this project has made.

Two files, one history:
  backtest.csv      simulated forecasts from the rolling-origin backtest
  forecast_log.csv  live forecasts, saved BEFORE the actuals exist; actuals and
                    ISO-NE's forecast are filled in on later runs

Where a day is in both, the live forecast wins.

Imports only pandas and numpy (plus config), because the in-browser version
of the app (stlite on GitHub Pages) loads this module and has nothing else.
"""

import os

import pandas as pd

from . import config as C

BACKTEST_FILE = "backtest.csv"
LOG_FILE = "forecast_log.csv"

# What calibration needs from each past forecast
CALIBRATION_COLS = [C.TARGET, "pred_raw", "pred_lo_raw", "pred_hi_raw", "target_date"]
# A day counts toward the plan-for peak only with this many observed hours
MIN_PEAK_HOURS = 20


def _typed(df):
    """A record frame as read from CSV -> indexed by UTC period, target_date as dates.
    Accepts period_utc either as the index or as a column (the app reads it as a column)."""
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if "period_utc" in df.columns:
        df = df.set_index("period_utc")
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "period_utc"
    df["target_date"] = pd.to_datetime(df["target_date"])
    return df


class ForecastRecord:
    """The backtest and the live log, typed and kept together."""

    def __init__(self, backtest=None, log=None):
        self.backtest = _typed(backtest)
        self.log = _typed(log)

    @classmethod
    def load(cls, data_dir=C.DATA_DIR):
        def read(name):
            path = os.path.join(data_dir, name)
            return pd.read_csv(path, index_col="period_utc") if os.path.exists(path) else None
        return cls(read(BACKTEST_FILE), read(LOG_FILE))

    # --- Reading -------------------------------------------------------
    def calibration_history(self):
        """Every past hour with a raw forecast, backtest then live, live winning.
        Hours whose actual hasn't arrived are kept; calibration drops them itself."""
        parts = [f[CALIBRATION_COLS] for f in (self.backtest, self.log)
                 if not f.empty and set(CALIBRATION_COLS) <= set(f.columns)]
        if not parts:
            return None
        h = pd.concat(parts)
        return h[~h.index.duplicated(keep="last")].sort_index()

    def daily_peaks(self, min_hours=MIN_PEAK_HOURS):
        """One row per complete day: the actual peak, the expected (forecast) peak,
        and the raw plan base (the day's highest uncalibrated 90th-percentile hour).
        `score` is how far the actual peak landed above that base."""
        parts = []
        for df in (self.backtest, self.log):
            if df.empty or "pred_hi_raw" not in df or C.TARGET not in df:
                continue
            df = df[df[C.TARGET].notna()]
            g = df.groupby("target_date")
            parts.append(pd.DataFrame({"actual": g[C.TARGET].max(), "expected": g["pred"].max(),
                                       "base": g["pred_hi_raw"].max(), "hours": g[C.TARGET].count()}))
        if not parts:
            return None
        d = pd.concat(parts)
        d = d[~d.index.duplicated(keep="last")].sort_index()
        d = d[d["hours"] >= min_hours]                 # skip partial days
        d["score"] = d["actual"] - d["base"]
        return d

    # --- Updating the live log ------------------------------------------
    def backfilled(self, demand, iso_forecast):
        """A copy whose live log has the actuals and ISO-NE forecasts that have
        arrived since earlier runs (ISO-NE's is only partly posted at issue time)."""
        new = ForecastRecord()
        new.backtest = self.backtest
        new.log = self.log.copy()
        if not new.log.empty:
            new.log[C.TARGET] = demand.reindex(new.log.index).combine_first(new.log.get(C.TARGET))
            new.log["iso_forecast_mw"] = iso_forecast.reindex(new.log.index).combine_first(
                new.log.get("iso_forecast_mw"))
        return new

    def log_with(self, forecast):
        """The live log with `forecast` added; a re-run replaces that day's forecast."""
        if self.log.empty:
            return forecast
        log = self.log[~self.log.index.isin(forecast.index)]
        return pd.concat([log, forecast]).sort_index()
