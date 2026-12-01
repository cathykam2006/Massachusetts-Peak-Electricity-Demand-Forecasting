"""
planning.py — the plan-for peak: how much capacity to plan for above the expected peak.

A shortfall costs far more than idle capacity, so planners hold more than the
expected peak. The plan-for level starts from the day's highest raw 90th-percentile
hour, then adds a margin learned from recent days: how far actual peaks landed
above that level. The margin is the quantile that would have held at the chosen
risk, and the risk level adapts (adaptive conformal): after a day the peak went
above the plan it tightens, after covered days it relaxes slightly. Only days
complete by the forecast origin (D-2 and earlier) count.

Inputs come from forecast.record.ForecastRecord.daily_peaks(). Imports only pandas
and numpy, because the in-browser version of the app loads this module.

    replay(history, risk)                    -> the rule replayed day by day, out of sample
    backtest_summary(replayed)               -> miss rate, average buffer, shortfalls
    plan_for_day(day_forecast, history, replayed, risk) -> (plan-for MW, calibrated?)
"""

import numpy as np
import pandas as pd

RISK_LEVELS = {"1 day in 10": 0.10, "1 day in 20": 0.05, "1 day in 50": 0.02}
PLAN_WINDOW_DAYS = 90   # recent days used to size the margin
MIN_PLAN_DAYS = 30      # need at least this many before trusting the margin
PLAN_GAMMA = 0.01       # how fast the risk level adapts after misses or hits


def plan_margin(hist, day, level):
    """Margin for `day` at quantile `level`, using only days complete by its forecast
    origin (D-2 and earlier)."""
    newest = pd.Timestamp(day) - pd.Timedelta(days=2)
    w = hist[(hist.index <= newest) & (hist.index > newest - pd.Timedelta(days=PLAN_WINDOW_DAYS))]
    if len(w) < MIN_PLAN_DAYS:
        return None
    return float(np.quantile(w["score"], min(max(level, 0.5), 0.999)))


def _apply_updates(alpha, pending, day, risk):
    """Adaptive conformal step: after each observed day, tighten the level if the peak
    went above the plan, relax it slightly if not. Days only count once they're
    complete by the forecast origin, two days before `day`."""
    for d in sorted(k for k in pending if k <= pd.Timestamp(day) - pd.Timedelta(days=2)):
        alpha += PLAN_GAMMA * (risk - pending.pop(d))
    return alpha


def replay(hist, risk):
    """Replay the planning rule day by day through history, out of sample.
    hist: ForecastRecord.daily_peaks(). Returns the daily plans, plus the adaptive
    state (alpha and the days not yet counted) to carry forward to new days."""
    if hist is None:
        return None
    alpha, pending, rows = risk, {}, []
    for day, r in hist.iterrows():
        alpha = _apply_updates(alpha, pending, day, risk)
        m = plan_margin(hist, day, 1 - alpha)
        if m is None:
            continue
        plan = max(r["base"] + m, r["expected"])
        miss = float(r["actual"] > plan)
        pending[day] = miss
        rows.append({"day": day, "actual": r["actual"], "expected": r["expected"], "plan": plan})
    return {"daily": pd.DataFrame(rows).set_index("day") if rows else None,
            "alpha": alpha, "pending": pending}


def backtest_summary(rep):
    """How the replayed rule did: miss rate, buffer size, shortfalls, and the fixed
    buffer on the expected peak that would have given the same miss rate."""
    if rep is None or rep["daily"] is None:
        return None
    d = rep["daily"].copy()
    d["buffer"] = d["plan"] - d["expected"]
    d["exceeded"] = d["actual"] > d["plan"]
    rate = d["exceeded"].mean()
    short = (d["actual"] - d["plan"])[d["exceeded"]]
    # A single fixed buffer on the expected peak, sized for the same miss rate
    fixed = float(np.quantile(d["actual"] - d["expected"], 1 - rate)) if 0 < rate < 1 else np.nan
    return {"daily": d, "rate": rate, "avg_buffer": d["buffer"].mean(),
            "avg_buffer_pct": (d["buffer"] / d["expected"]).mean() * 100,
            "avg_shortfall": short.mean() if len(short) else 0.0,
            "max_shortfall": short.max() if len(short) else 0.0, "fixed_buffer": fixed}


def plan_for_day(lf, hist, rep, risk):
    """Plan-for peak for one forecast day (`lf`: that day's forecast rows).
    Falls back to the top of the 80% range until there is enough history."""
    if hist is None or rep is None or "pred_hi_raw" not in lf:
        return float(lf["pred_hi"].max()), False
    day = lf["target_date"].iloc[0]
    alpha = _apply_updates(rep["alpha"], dict(rep["pending"]), day, risk)
    m = plan_margin(hist, day, 1 - alpha)
    if m is None:
        return float(lf["pred_hi"].max()), False
    return float(max(lf["pred_hi_raw"].max() + m, lf["pred"].max())), True
