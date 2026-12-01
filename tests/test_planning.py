"""Tests for the plan-for peak (forecast/planning.py)."""

import numpy as np
import pandas as pd
import pytest

from forecast import planning


def _history(days=1500, seed=0, start="2022-01-01"):
    """Synthetic daily peaks shaped like ForecastRecord.daily_peaks(): the actual
    peak lands a random amount (sd 400 MW) above the raw 90th-percentile base."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days, freq="D")
    base = 15_000 + 1_000 * np.sin(np.arange(days) / 58)
    score = rng.normal(-300, 400, days)
    return pd.DataFrame({"actual": base + score, "expected": base - 600, "base": base,
                         "hours": 24, "score": score}, index=idx)


@pytest.mark.parametrize("risk", list(planning.RISK_LEVELS.values()))
def test_miss_rate_settles_near_the_chosen_risk(risk):
    summary = planning.backtest_summary(planning.replay(_history(), risk))
    assert summary["rate"] == pytest.approx(risk, abs=0.02)


def test_lower_risk_means_a_bigger_buffer():
    h = _history()
    buffers = [planning.backtest_summary(planning.replay(h, r))["avg_buffer"]
               for r in sorted(planning.RISK_LEVELS.values(), reverse=True)]
    assert buffers == sorted(buffers)


def test_plan_is_never_below_the_expected_peak():
    d = planning.replay(_history(), 0.10)["daily"]
    assert (d["plan"] >= d["expected"]).all()


def test_margin_ignores_the_last_day_before_the_forecast():
    """At the origin (10 AM on D-1), D-1 isn't complete, so it can't count."""
    h = _history(200)
    day = h.index[150]
    before = planning.plan_margin(h, day, 0.95)
    h.loc[day - pd.Timedelta(days=1), "score"] = 1e6
    assert planning.plan_margin(h, day, 0.95) == before
    h.loc[day - pd.Timedelta(days=2), "score"] = 1e6
    assert planning.plan_margin(h, day, 0.95) != before


def _day_forecast(date, pred_hi=16_000.0, pred=15_000.0, pred_hi_raw=15_800.0):
    return pd.DataFrame({"target_date": pd.Timestamp(date), "pred": pred,
                         "pred_hi": pred_hi, "pred_hi_raw": pred_hi_raw}, index=range(24))


def test_falls_back_to_the_top_of_the_range_without_history():
    assert planning.plan_for_day(_day_forecast("2026-11-06"), None, None, 0.05) == (16_000.0, False)


def test_falls_back_until_thirty_days_are_complete():
    h = _history(31, start="2026-10-01")
    rep = planning.replay(h, 0.05)
    # Oct 31's origin has Oct 1-29 complete (29 days); Nov 1's has Oct 1-30 (30 days)
    assert planning.plan_for_day(_day_forecast("2026-10-31"), h, rep, 0.05)[1] is False
    assert planning.plan_for_day(_day_forecast("2026-11-01"), h, rep, 0.05)[1] is True


def test_plan_for_a_new_day_is_base_plus_margin():
    h = _history()
    rep = planning.replay(h, 0.05)
    day = h.index[-1] + pd.Timedelta(days=1)
    plan, calibrated = planning.plan_for_day(_day_forecast(day), h, rep, 0.05)
    alpha = planning._apply_updates(rep["alpha"], dict(rep["pending"]), day, 0.05)
    assert calibrated
    assert plan == pytest.approx(15_800.0 + planning.plan_margin(h, day, 1 - alpha))
