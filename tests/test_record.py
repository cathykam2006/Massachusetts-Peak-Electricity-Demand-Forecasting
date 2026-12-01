"""Tests for the forecast record (forecast/record.py)."""

import numpy as np
import pandas as pd

from forecast import config as C
from forecast.record import ForecastRecord


def _day(date, actual, pred, hi_raw, hours=24, as_column=False):
    """One day of record rows as read from CSV: period_utc index (or column)."""
    idx = pd.date_range(f"{date} 05:00", periods=hours, freq="h", tz="UTC")
    df = pd.DataFrame({"target_date": date, C.TARGET: actual, "pred_raw": pred,
                       "pred_lo_raw": pred - 500, "pred_hi_raw": hi_raw, "pred": pred,
                       "iso_forecast_mw": np.nan},
                      index=idx.strftime("%Y-%m-%d %H:%M:%S+00:00"))
    df.index.name = "period_utc"
    return df.reset_index() if as_column else df


def test_live_days_override_backtest_days():
    bt = pd.concat([_day("2026-11-01", 14_000.0, 13_000.0, 15_000.0),
                    _day("2026-11-02", 14_000.0, 13_000.0, 15_000.0)])
    log = _day("2026-11-02", 14_000.0, 14_500.0, 15_000.0)
    h = ForecastRecord(bt, log).calibration_history()
    assert len(h) == 48 and h.index.is_unique
    assert (h.loc[h["target_date"] == "2026-11-02", "pred_raw"] == 14_500.0).all()
    assert (h.loc[h["target_date"] == "2026-11-01", "pred_raw"] == 13_000.0).all()


def test_no_history_means_none():
    assert ForecastRecord().calibration_history() is None
    assert ForecastRecord().daily_peaks() is None


def test_daily_peaks_skip_partial_days_and_score_against_the_raw_base():
    full = _day("2026-11-01", 14_000.0, 13_500.0, 13_800.0)
    partial = _day("2026-11-02", 14_000.0, 13_500.0, 13_800.0)
    partial.iloc[19:, partial.columns.get_loc(C.TARGET)] = np.nan   # only 19 hours observed
    d = ForecastRecord(log=pd.concat([full, partial])).daily_peaks()
    assert list(d.index) == [pd.Timestamp("2026-11-01")]
    assert d.loc["2026-11-01", "score"] == 200.0
    assert len(ForecastRecord(log=pd.concat([full, partial])).daily_peaks(min_hours=19)) == 2


def test_accepts_period_utc_as_a_column_like_the_app_reads_it():
    a = ForecastRecord(log=_day("2026-11-01", 14_000.0, 13_500.0, 13_800.0)).daily_peaks()
    b = ForecastRecord(log=_day("2026-11-01", 14_000.0, 13_500.0, 13_800.0, as_column=True)).daily_peaks()
    pd.testing.assert_frame_equal(a, b)


def test_backfill_keeps_known_values_and_fills_new_ones():
    log = _day("2026-11-01", np.nan, 13_500.0, 13_800.0)
    log.iloc[0, log.columns.get_loc(C.TARGET)] = 12_345.0
    rec = ForecastRecord(log=log)
    demand = pd.Series(14_000.0, index=rec.log.index)
    out = rec.backfilled(demand, pd.Series(dtype=float)).log
    assert out[C.TARGET].iloc[0] == 14_000.0          # newer data wins
    assert (out[C.TARGET].iloc[1:] == 14_000.0).all()
    assert rec.log[C.TARGET].isna().sum() == 23        # the original is untouched


def test_log_with_replaces_a_rerun_day():
    rec = ForecastRecord(log=pd.concat([_day("2026-11-01", 1.0, 1.0, 1.0),
                                        _day("2026-11-02", 1.0, 1.0, 1.0)]))
    rerun = rec.log[rec.log["target_date"] == "2026-11-02"].assign(pred=2.0)
    out = rec.log_with(rerun)
    assert len(out) == 48 and out.index.is_unique
    assert (out.loc[out["target_date"] == "2026-11-02", "pred"] == 2.0).all()
