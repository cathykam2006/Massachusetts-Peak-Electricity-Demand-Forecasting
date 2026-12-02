"""
app.py — Streamlit app for the Massachusetts / ISO-NE day-ahead demand forecast.

Reads only the files written by train_dayahead.py and forecast_tomorrow.py
(data/dayahead/). No models are loaded or trained here, so the app stays fast.

    streamlit run app.py
"""

import json
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from forecast import planning
from forecast.planning import RISK_LEVELS
from forecast.record import ForecastRecord

st.set_page_config(page_title="New England Day-Ahead Demand Forecast",
                   page_icon=":material/bolt:", layout="wide")

DATA = "data/dayahead"
TZ = "America/New_York"
TARGET = "demand_mw"

# Palette (matches .streamlit/config.toml)
INK, OURS, BAND, ISO, PEAK = "#1E2B3A", "#11698E", "#BBD9E6", "#C2185B", "#D9900F"
SEASON_COLORS = {"Winter": "#3B6EA8", "Spring": "#6AA67A", "Summer": "#D9900F", "Fall": "#9C6B4E"}

LINE, SURFACE, MUTE = "#DDE4EA", "#F6F8FA", "#5A6B7B"
BOLT_SVG = ("<svg viewBox='0 0 24 24' width='20' height='20' aria-hidden='true'>"
            "<path d='M13 2 4 14h7l-1 8 9-12h-7z' fill='#D9900F' stroke='#B87708' "
            "stroke-width='1.2' stroke-linejoin='round'/></svg>")

STYLE = f"""<style>
/* type and rhythm */
h1 {{ font-size: clamp(1.9rem, 2.6vw, 2.5rem) !important; letter-spacing: -0.01em; padding-bottom: .25rem !important; }}
h2, h3 {{ letter-spacing: -0.005em; text-wrap: balance; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.5rem; max-width: 1240px; }}
[data-testid="stMarkdownContainer"] p {{ max-width: 78ch; }}
.eyebrow {{ font-size: .78rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
           color: {OURS}; margin: 0 0 .2rem; }}
.lede {{ color: {MUTE}; font-size: 1.02rem; margin: -.4rem 0 1rem; max-width: 78ch; }}

/* metric cards */
[data-testid="stMetric"] {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px;
                           padding: 14px 16px 12px; height: 100%; }}
[data-testid="stMetricLabel"] p {{ font-weight: 600; color: {MUTE}; font-size: .85rem; }}
[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; font-weight: 700; color: {INK}; }}

/* forecast hero */
.hero {{ border: 1px solid {LINE}; border-left: 5px solid {OURS}; border-radius: 14px;
        padding: 18px 22px; margin: .25rem 0 1rem; background: linear-gradient(180deg, #FFFFFF, {SURFACE}); }}
.hero h2 {{ font-size: clamp(1.35rem, 2.1vw, 1.85rem); line-height: 1.2; margin: 0 0 .5rem; padding: 0; color: {INK}; }}
.hero h2 b {{ color: {OURS}; font-variant-numeric: tabular-nums; }}
.hero p {{ margin: 0; color: {INK}; max-width: 80ch; }}
.hero .plan {{ color: #9A5F00; }}

/* chart legend */
.legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: .9rem; margin: .25rem 0 .35rem; color: {INK}; }}
.legend span {{ display: inline-flex; align-items: center; gap: 7px; }}
.legend svg {{ flex: none; }}

/* tabs */
[data-baseweb="tab-list"] button {{ min-height: 44px; }}
[data-baseweb="tab-list"] button p {{ font-size: 1rem; font-weight: 600; }}

/* sidebar */
section[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
.brand {{ display: flex; gap: 10px; align-items: flex-start; margin: 0 0 .35rem; }}
.brand svg {{ margin-top: 3px; }}
.brand b {{ display: block; font-size: 1.08rem; line-height: 1.25; color: {INK}; }}
.brand small {{ color: {MUTE}; font-size: .85rem; }}
.side-label {{ font-size: .74rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
              color: {MUTE}; margin: 1.1rem 0 .3rem; }}
/* page navigation: radio list styled as nav links (Streamlit 1.65+ radio markup) */
.st-key-nav [role="radiogroup"] {{ gap: 2px; width: 100%; display: flex; flex-direction: column; align-items: stretch; }}
.st-key-nav [role="radiogroup"] > div, .st-key-nav div:has(> [data-testid="stRadioOption"]) {{ width: 100%; display: block; }}
.st-key-nav [data-testid="stRadioOption"] {{ width: 100%; margin: 0; padding: 9px 12px; border-radius: 9px;
    min-height: 42px; display: flex; align-items: center; cursor: pointer; transition: background-color .12s; }}
.st-key-nav [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {{ display: none; }}
.st-key-nav [data-testid="stRadioOption"]:hover {{ background: #E3EAF0; }}
.st-key-nav [data-testid="stRadioOption"][data-selected="true"] {{ background: #FFFFFF;
    box-shadow: 0 1px 2px #1E2B3A1A, inset 3px 0 0 {OURS}; }}
.st-key-nav [data-testid="stRadioOption"][data-selected="true"] p {{ color: {OURS}; font-weight: 700; }}
.st-key-nav [data-testid="stRadioOption"][data-focus-visible="true"] {{ outline: 2px solid {OURS}; outline-offset: 1px; }}
.st-key-nav [data-testid="stRadioOption"] p {{ font-size: .98rem; }}
/* risk picker: segmented control look */
.st-key-risk [role="radiogroup"] {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0; width: 100%;
    background: #E3EAF0; border-radius: 10px; padding: 3px; }}
.st-key-risk [role="radiogroup"] > div {{ display: flex; }}
.st-key-risk [data-testid="stRadioOption"] {{ flex: 1; margin: 0; display: flex; justify-content: center; align-items: center;
    padding: 7px 4px; border-radius: 8px; min-height: 40px; cursor: pointer; }}
.st-key-risk [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {{ display: none; }}
.st-key-risk [data-testid="stRadioOption"][data-selected="true"] {{ background: #FFFFFF; box-shadow: 0 1px 3px #1E2B3A26; }}
.st-key-risk [data-testid="stRadioOption"][data-selected="true"] p {{ color: {OURS}; font-weight: 700; }}
.st-key-risk [data-testid="stRadioOption"][data-focus-visible="true"] {{ outline: 2px solid {OURS}; }}
.st-key-risk [data-testid="stRadioOption"] p {{ font-size: .86rem; white-space: nowrap; }}
.st-key-risk [data-testid="stWidgetLabel"] p {{ font-size: .86rem; color: {MUTE}; }}
.live {{ display: inline-flex; align-items: center; gap: 8px; font-weight: 600; font-size: .86rem; white-space: nowrap; margin-top: .6rem;
        color: #1B6B3A; background: #E6F4EA; border: 1px solid #BFE3CB; border-radius: 999px; padding: 4px 12px 4px 10px; }}
.live i {{ width: 9px; height: 9px; border-radius: 50%; background: #1E9E4A; position: relative; }}
.live i::after {{ content: ""; position: absolute; inset: 0; border-radius: 50%; background: #1E9E4A;
                 animation: ping 1.8s ease-out infinite; }}
@keyframes ping {{ from {{ transform: scale(1); opacity: .6; }} to {{ transform: scale(2.6); opacity: 0; }} }}
@media (prefers-reduced-motion: reduce) {{ .live i::after {{ animation: none; }} }}
[data-testid="stMarkdownContainer"] p.fresh {{ font-size: .85rem; line-height: 1.45; color: {MUTE}; margin: .35rem 0; display: flex; gap: 7px; }}
.fresh::before {{ content: ""; flex: none; width: 6px; height: 6px; margin-top: .5em; border-radius: 50%; background: {OURS}; }}
[data-testid="stDeployButton"] {{ display: none; }}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(> iframe[height="0"]),
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(iframe[height="0"]) {{ display: none; }}
.st-key-sfx {{ margin-top: .6rem; }}
</style>"""
st.markdown(STYLE, unsafe_allow_html=True)


def click_sounds(enabled):
    """Short UI sounds on clicks. Runs in the main page (the component iframe is same-origin),
    installs its listener once, and only updates the on/off flag on later reruns."""
    components.html(f"""<script>
(() => {{
  const P = window.parent;
  P.__sfxOn = {str(bool(enabled)).lower()};
  if (P.__sfxInstalled) return;
  P.__sfxInstalled = true;
  let ac = null, last = 0;
  const ctx = () => {{ ac = ac || new (P.AudioContext || P.webkitAudioContext)();
                       if (ac.state === "suspended") ac.resume(); return ac; }};
  const blip = (c, t, f1, f2, dur, vol, type) => {{
    const o = c.createOscillator(), g = c.createGain();
    o.type = type; o.frequency.setValueAtTime(f1, t); o.frequency.exponentialRampToValueAtTime(f2, t + dur);
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(vol, t + 0.004);
    g.gain.exponentialRampToValueAtTime(0.0008, t + dur);
    o.connect(g).connect(c.destination); o.start(t); o.stop(t + dur + 0.02);
  }};
  const noise = (c, t, freq, dur, vol) => {{
    const b = c.createBuffer(1, Math.max(1, c.sampleRate * dur | 0), c.sampleRate), d = b.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / d.length, 5);
    const s = c.createBufferSource(), f = c.createBiquadFilter(), g = c.createGain();
    s.buffer = b; f.type = "bandpass"; f.frequency.value = freq; f.Q.value = 1.5; g.gain.value = vol;
    s.connect(f).connect(g).connect(c.destination); s.start(t);
  }};
  const play = (kind) => {{
    const c = ctx(), t = c.currentTime + 0.005;
    if (kind === "nav") {{ blip(c, t, 520, 560, 0.09, 0.10, "sine"); blip(c, t + 0.07, 780, 820, 0.12, 0.09, "sine"); }}
    else if (kind === "switch") {{ noise(c, t, 2800, 0.025, 0.35); blip(c, t, 210, 120, 0.06, 0.16, "triangle"); }}
    else {{ blip(c, t, 1600, 1100, 0.035, 0.07, "sine"); }}
  }};
  P.document.addEventListener("click", (e) => {{
    if (!P.__sfxOn) return;
    const el = e.target.closest("button, a, summary, input, label, [role=button], [role=tab], [role=option], " +
                                "[data-testid=stRadioOption], [role=combobox], [data-testid=stSelectbox], " +
                                "[data-baseweb=select], [data-testid=stDateInput], [data-testid=stExpander] summary");
    if (!el) return;
    const now = performance.now(); if (now - last < 70) return; last = now;
    try {{
      if (el.closest(".st-key-nav")) play("nav");
      else if (el.closest("[data-testid=stRadioOption], [role=tab], [data-testid=stCheckbox], .st-key-sfx")) play("switch");
      else play("tick");
    }} catch (err) {{}}
  }}, true);
}})();
</script>""", height=0)


def page_header(title, lede=None, eyebrow=None):
    """Consistent page header: optional eyebrow, the title, an optional one-line summary."""
    if eyebrow:
        st.markdown(f"<p class='eyebrow'>{eyebrow}</p>", unsafe_allow_html=True)
    st.title(title)
    if lede:
        st.markdown(f"<p class='lede'>{lede}</p>", unsafe_allow_html=True)


def draw_chart(chart):
    """Render an Altair chart with the app's shared chart styling."""
    chart = (chart.configure_axis(gridColor="#E8EDF1", domainColor="#C9D3DB", tickColor="#C9D3DB",
                                  labelColor=MUTE, titleColor=MUTE, labelFontSize=12, titleFontSize=12,
                                  titleFontWeight="normal")
                  .configure_view(strokeWidth=0)
                  .configure_legend(labelFontSize=13, symbolSize=120, labelColor=INK))
    st.altair_chart(chart, width="stretch")


FRIENDLY = {
    "hour": "Hour of day", "dayofweek": "Day of week", "month": "Month",
    "doy_sin": "Season (sin)", "doy_cos": "Season (cos)", "is_weekend": "Weekend",
    "is_holiday": "Holiday", "is_holiday_season": "Christmas–New Year week",
    "temp_c": "Forecast temperature", "dewpoint_c": "Forecast dew point",
    "rh_pct": "Forecast humidity", "wind_kmh": "Forecast wind speed",
    "cloud_pct": "Forecast cloud cover", "ghi_wm2": "Forecast sunshine",
    "hdh": "Heating degree hours", "cdh": "Cooling degree hours",
    "temp_max_d": "Day's forecast high", "temp_min_d": "Day's forecast low",
    "temp_mean_d": "Day's forecast mean temperature", "temp_mean_3d_wtd": "3-day heat buildup",
    "cdd_d": "Cooling degree day", "hdd_d": "Heating degree day",
    "ghi_sum_d": "Day's total sunshine", "ghi_x_daylight": "Midday sunshine",
    "load_same_hour_d2": "Demand, same hour 2 days ago",
    "load_same_hour_d7": "Demand, same hour last week",
    "load_same_hour_d14": "Demand, same hour 2 weeks ago",
    "load_peak_d2": "Peak 2 days ago", "load_mean_d2": "Average 2 days ago",
    "load_peak_d7": "Peak a week ago", "load_d1_morning_mean": "This morning's demand",
    "load_d1_last_obs": "Latest observed demand",
    "load_d1_morning_vs_lastweek": "This morning vs. last week",
}
NOT_FEATURES = {TARGET, "ts_local", "period_utc", "time", "Unnamed: 0"}


# ---------------------------------------------------------------------------
# Loading and helpers
# ---------------------------------------------------------------------------
def _local_naive(series):
    """Parse timestamps and express them as New England wall-clock time."""
    return pd.to_datetime(series, utc=True).dt.tz_convert(TZ).dt.tz_localize(None)


def load(name):
    """Read a data file. The cache is keyed on the file's modification time, so
    when the daily job commits a new forecast the app shows it right away
    (a fixed one-hour cache once showed yesterday's forecast as stale)."""
    path = f"{DATA}/{name}"
    if not os.path.exists(path):
        return None
    return _load_file(name, os.path.getmtime(path))


@st.cache_data
def _load_file(name, mtime):
    path = f"{DATA}/{name}"
    if name.endswith(".json"):
        with open(path) as f:
            return json.load(f)
    if name.endswith(".npy"):
        return np.load(path)
    df = pd.read_csv(path)
    if "period_utc" in df:
        df["time"] = _local_naive(df["period_utc"])
    elif "ts_local" in df:
        df["time"] = _local_naive(df["ts_local"])
    if "target_date" in df:
        df["target_date"] = pd.to_datetime(df["target_date"])
    return df


def season_of(month):
    return np.select([np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]),
                      np.isin(month, [6, 7, 8])], ["Winter", "Spring", "Summer"], "Fall")


def mape(actual, pred):
    m = actual.notna() & pred.notna()
    return float((np.abs(pred[m] - actual[m]) / actual[m]).mean() * 100) if m.any() else np.nan


def mape_by(df, key, pred_col):
    return pd.Series({k: mape(g[TARGET], g[pred_col]) for k, g in df.groupby(key)})


def fmt_table(df):
    return df.style.format({c: "{:,.0f}" if "MW" in c else "{:.2f}" for c in df.columns})


def forecast_chart(df, show_actual=False, show_iso=True, show_ours=True, height=380):
    """Band + forecast line (+ ISO-NE, + actual): the core visual of the app.
    Layer order: band, actual, our forecast, ISO-NE on top, so the thin dashed
    ISO line is never hidden where it overlaps the actual line."""
    multi_day = df["time"].dt.date.nunique() > 1
    x = alt.X("time:T", title=None,
              axis=alt.Axis(format="%a %b %-d" if multi_day else "%-I %p", labelAngle=0))
    base = alt.Chart(df).encode(x=x)
    hour_tip = alt.Tooltip("time:T", format="%a %b %-d, %-I %p", title="Hour")
    y_scale = alt.Scale(zero=False)
    layers = []
    if show_ours:
        layers.append(base.mark_area(color=BAND, opacity=0.85).encode(
            y=alt.Y("pred_lo:Q", title="Demand (MW)", scale=y_scale), y2="pred_hi:Q",
            tooltip=[hour_tip, alt.Tooltip("pred_lo:Q", format=",.0f", title="Low end"),
                     alt.Tooltip("pred_hi:Q", format=",.0f", title="High end")]))
    if show_actual and df[TARGET].notna().any():
        layers.append(base.mark_line(color=INK, strokeWidth=1.8).encode(
            y=alt.Y(f"{TARGET}:Q", title="Demand (MW)", scale=y_scale),
            tooltip=[hour_tip, alt.Tooltip(f"{TARGET}:Q", format=",.0f", title="Actual")]))
    if show_ours:
        layers.append(base.mark_line(color=OURS, strokeWidth=2.5).encode(
            y=alt.Y("pred:Q", title="Demand (MW)", scale=y_scale),
            tooltip=[hour_tip, alt.Tooltip("pred:Q", format=",.0f", title="Our forecast")]))
    if show_iso and "iso_forecast_mw" in df and df["iso_forecast_mw"].notna().any():
        layers.append(base.mark_line(color=ISO, strokeDash=[7, 4], strokeWidth=2.2).encode(
            y=alt.Y("iso_forecast_mw:Q", title="Demand (MW)", scale=y_scale),
            tooltip=[hour_tip, alt.Tooltip("iso_forecast_mw:Q", format=",.0f", title="ISO-NE forecast")]))
    return alt.layer(*layers).properties(height=height)


def miss_chart(df, height=200):
    """Our forecast minus actual, hour by hour. Zero = perfect; above zero =
    forecast too high, below = too low. Makes small gaps visible."""
    d = df[["time", TARGET, "pred"]].dropna().copy()
    d["Miss"] = d["pred"] - d[TARGET]
    multi_day = d["time"].dt.date.nunique() > 1
    axis = (alt.Axis(format="%a %b %-d", tickCount="day", labelAngle=0) if multi_day
            else alt.Axis(format="%-I %p", labelAngle=0))
    bars = alt.Chart(d).mark_bar(width=3).encode(
        x=alt.X("time:T", title=None, axis=axis),
        y=alt.Y("Miss:Q", title="Forecast − actual (MW)"),
        color=alt.condition("datum.Miss >= 0", alt.value(OURS), alt.value(PEAK)),
        tooltip=[alt.Tooltip("time:T", format="%a %b %-d, %-I %p", title="Hour"),
                 alt.Tooltip(f"{TARGET}:Q", format=",.0f", title="Actual"),
                 alt.Tooltip("pred:Q", format=",.0f", title="Our forecast"),
                 alt.Tooltip("Miss:Q", format="+,.0f", title="Miss (MW)")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=INK, strokeWidth=1).encode(y="y:Q")
    return (bars + zero).properties(height=height)


def comparison_view(df, key=None, height=340):
    """Actual demand against our forecast, then the hour-by-hour miss.
    On a single day, also draws that day's plan-for level as a dashed line."""
    chart = forecast_chart(df, show_actual=True, show_iso=False, height=height)
    items = [("Actual", INK, "line"), ("Our forecast", OURS, "line"), ("80% range", BAND, "band")]
    if df["target_date"].nunique() == 1:
        # Size the plan from the full day's forecast, not just the hours already observed
        day, log = df["target_date"].iloc[0], load("forecast_log.csv")
        full = log[log["target_date"] == day] if log is not None else df
        plan, _ = plan_for_day(full if len(full) else df,
                               RISK_LEVELS[st.session_state.get("risk", "1 day in 20")])
        plan_line = alt.Chart(pd.DataFrame({"plan": [plan]})).mark_rule(
            color=PEAK, strokeDash=[6, 4], strokeWidth=2).encode(
            y=alt.Y("plan:Q", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("plan:Q", format=",.0f", title="Plan-for peak")])
        chart = alt.layer(chart, plan_line).properties(height=height)
        items.append((f"Plan-for peak ({plan:,.0f} MW)", PEAK, "dash"))
    legend(items)
    draw_chart(chart)
    st.markdown("**How far our forecast missed, hour by hour**")
    draw_chart(miss_chart(df))
    st.caption("Zero is a perfect forecast. Blue bars: forecast too high. Amber bars: forecast too low.")


def legend(items):
    """Inline legend: layered Altair charts don't build one on their own."""
    parts = []
    for label, color, style in items:
        if style == "band":
            mark = f"<rect x='0' y='2' width='22' height='10' rx='2' fill='{color}'/>"
        else:
            dash = " stroke-dasharray='5 3'" if style == "dash" else ""
            mark = f"<line x1='0' y1='7' x2='22' y2='7' stroke='{color}' stroke-width='3'{dash}/>"
        parts.append(f"<span><svg width='22' height='14' aria-hidden='true'>{mark}</svg>{label}</span>")
    st.markdown(f"<div class='legend'>{''.join(parts)}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Planning buffer (the plan-for peak): the rule lives in forecast/planning.py.
# These wrappers only cache it, keyed on when the record files last changed.
# ---------------------------------------------------------------------------
def _data_version():
    """Modification times of the files the planning-buffer math is built from."""
    return tuple(os.path.getmtime(f"{DATA}/{n}") if os.path.exists(f"{DATA}/{n}") else 0
                 for n in ("backtest.csv", "forecast_log.csv"))


def daily_peak_history():
    return _daily_peak_history(_data_version())


def plan_replay(risk):
    return _plan_replay(risk, _data_version())


def plan_backtest(risk):
    return _plan_backtest(risk, _data_version())


@st.cache_data
def _daily_peak_history(version):
    """Complete days from the backtest and the scored live log: actual peak,
    expected peak, and the raw plan base (highest uncalibrated P90 hour)."""
    return ForecastRecord(load("backtest.csv"), load("forecast_log.csv")).daily_peaks()


@st.cache_data
def _plan_replay(risk, version):
    return planning.replay(daily_peak_history(), risk)


@st.cache_data
def _plan_backtest(risk, version):
    return planning.backtest_summary(plan_replay(risk))


def plan_for_day(lf, risk):
    """Plan-for peak for one forecast day; falls back to the top of the 80% range."""
    return planning.plan_for_day(lf, daily_peak_history(), plan_replay(risk), risk)


def iso_complete(df):
    """ISO-NE posts tomorrow's forecast during the day; treat it as missing until
    it covers most of the day, so a few overnight hours aren't read as the peak."""
    return "iso_forecast_mw" in df and df["iso_forecast_mw"].notna().sum() >= 20


FULL_LEGEND = [("Actual", INK, "line"), ("Our forecast", OURS, "line"),
               ("80% range", BAND, "band"), ("ISO-NE's forecast", ISO, "dash")]


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_tomorrow():
    """Today's and tomorrow's forecasts side by side (as tabs). Today's was issued
    yesterday morning; tomorrow's is issued late this morning, because it uses
    this morning's demand. Both come from the forecast log, so nothing is ever
    shown as 'tomorrow' that isn't."""
    log = load("forecast_log.csv")
    if log is None or log.empty:
        st.title("Today and tomorrow")
        st.info("No forecast has been issued yet. Run `python forecast_tomorrow.py`, "
                "or open the repo's Actions tab and run **Daily day-ahead forecast**.")
        return
    now_et = pd.Timestamp.now(tz=TZ)
    today = pd.Timestamp(now_et.date())
    tomorrow = today + pd.Timedelta(days=1)

    def day_frame(day):
        d = log[log["target_date"] == day]
        if d.empty:
            return None
        d = d[d["issued_at"] == d["issued_at"].max()]   # latest issue for that day
        return d.sort_values("period_utc").reset_index(drop=True)

    today_lf, tomorrow_lf = day_frame(today), day_frame(tomorrow)
    page_header("Today and tomorrow", eyebrow="Day-ahead forecast · ISO New England")
    tabs = st.tabs([f"Today, {today:%a %b %-d}", f"Tomorrow, {tomorrow:%a %b %-d}"])
    with tabs[0]:
        if today_lf is None:
            st.warning(f"No forecast was issued for {today:%B %-d}: yesterday's automatic "
                       "update didn't run.")
        else:
            _render_forecast(today_lf, show_actual=True)
    with tabs[1]:
        if tomorrow_lf is not None:
            _render_forecast(tomorrow_lf)
        elif now_et.hour >= 20:
            st.warning(f"Tomorrow's forecast ({tomorrow:%B %-d}) should have been issued today "
                       "but the automatic update hasn't run. It will appear after the next "
                       "successful run.")
        else:
            st.info(f"Tomorrow's forecast ({tomorrow:%A, %B %-d}) comes out later today "
                    f"({today:%A, %B %-d}). The automatic run is scheduled from 10:41 AM ET, but "
                    "GitHub often starts it later, so it usually appears by mid-afternoon. "
                    "Today's forecast is in the first tab.")


def _render_forecast(lf, show_actual=False):
    peak = lf.loc[lf["pred"].idxmax()]
    t = peak["time"]
    issued = pd.Timestamp(lf["issued_at"].iloc[0])
    risk_label = st.session_state.get("risk", "1 day in 20")
    risk = RISK_LEVELS[risk_label]
    plan, calibrated = plan_for_day(lf, risk)
    pb = plan_backtest(risk) if calibrated else None
    track = (f" Sized so the actual peak goes above it about {risk_label} (backtest: "
             f"{pb['rate'] * 100:.0f}% of days)." if pb else "")
    st.markdown(
        f"<div class='hero'><p class='eyebrow'>{t:%A, %B %-d}</p>"
        f"<h2>New England demand peaks near <b>{peak['pred']:,.0f}&nbsp;MW</b> around "
        f"<b>{t:%-I&nbsp;%p}</b></h2>"
        f"<p>Plan for up to <b class='plan'>{plan:,.0f} MW</b>, a {plan - peak['pred']:,.0f} MW buffer "
        f"above the expected peak.{track} Issued {issued:%B %-d at %-I:%M %p} ET, before any of "
        f"these hours happened.</p></div>", unsafe_allow_html=True)

    show_iso = iso_complete(lf)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Expected peak", f"{peak['pred']:,.0f} MW")
    c2.metric("Plan-for peak", f"{plan:,.0f} MW",
              delta=f"+{plan - peak['pred']:,.0f} MW buffer", delta_color="off")
    c3.metric("Expected peak hour", f"{t:%-I %p}")
    if show_iso:
        iso_peak = lf["iso_forecast_mw"].max()
        c4.metric("ISO-NE's peak forecast", f"{iso_peak:,.0f} MW",
                  delta=f"{iso_peak - peak['pred']:+,.0f} MW vs. ours", delta_color="off")
    else:
        c4.metric("ISO-NE's peak forecast", "Pending", delta="Full day not posted yet",
                  delta_color="off", delta_arrow="off")

    items = FULL_LEGEND[1:3] + ([FULL_LEGEND[3]] if show_iso else []) + [("Plan-for level", PEAK, "dash")]
    legend(items)
    peak_pt = alt.Chart(pd.DataFrame([peak])).encode(x="time:T", y="pred:Q")
    plan_df = pd.DataFrame({"plan": [plan], "label": [f"Plan for {plan:,.0f} MW"]})
    plan_rule = alt.Chart(plan_df).mark_rule(color=PEAK, strokeDash=[6, 4], strokeWidth=1.5).encode(
        y=alt.Y("plan:Q", scale=alt.Scale(zero=False)))
    plan_text = alt.Chart(plan_df).mark_text(align="left", dx=4, dy=-8, color=PEAK, fontSize=12).encode(
        y="plan:Q", x=alt.value(0), text="label:N")
    hr = t.hour
    align, dx = ("right", -10) if hr >= 15 else ("left", 10) if hr <= 8 else ("center", 0)
    label = alt.value(f"Expected peak {peak['pred']:,.0f} MW")
    chart = (forecast_chart(lf, show_actual=show_actual, show_iso=show_iso) + plan_rule + plan_text
             + peak_pt.mark_point(color=PEAK, size=130, filled=True, stroke="white", strokeWidth=2)
             + peak_pt.mark_text(align=align, dx=dx, dy=-16, fontWeight="bold", fontSize=13,
                                 stroke="white", strokeWidth=5, strokeJoin="round").encode(text=label)
             + peak_pt.mark_text(align=align, dx=dx, dy=-16, color=OURS, fontWeight="bold",
                                 fontSize=13).encode(text=label))
    draw_chart(chart)

    with st.expander("How this forecast is made"):
        st.markdown(
            "Each morning the model forecasts all 24 hours of the next day using only what's "
            "known at that moment: the calendar, the weather forecast for eight New England "
            "cities weighted by population, demand through two days ago, and this morning's "
            "demand so far. A calibration step corrects recent bias and sizes the 80% range "
            "from how often recent forecasts missed. The plan-for level starts from the day's "
            "highest 90th-percentile hour and adds a margin learned from the last 90 days of "
            "actual peaks, sized to the risk level chosen in the sidebar. Models were trained "
            "on data through "
            f"{lf['models_trained_through'].iloc[0]}. See **How it works** for details.")


def page_track_record():
    page_header("Live track record", eyebrow="Scored every day",
                lede="Every forecast is saved before the day it predicts. Once actual demand comes in, "
                     "it's scored here alongside ISO-NE's own day-ahead forecast.")
    log = load("forecast_log.csv")
    if log is not None and not log.empty:
        # Forecasts made before versioning: the model trained through Oct 6 used a
        # single weather model; later ones used the 4-model blend + peak model.
        inferred = np.where(log["models_trained_through"].astype(str) <= "2026-10-06",
                            "v2: single weather model",
                            "v3: 4-model weather blend + daily-peak model")
        if "model_version" in log:
            log["model_version"] = log["model_version"].fillna(pd.Series(inferred, index=log.index))
        else:
            log["model_version"] = inferred
        versions = sorted(log["model_version"].unique(), reverse=True)
        if len(versions) > 1:
            pick_v = st.radio("Model version", ["All versions"] + versions, index=1,
                              horizontal=True, key="track_version")
            if pick_v != "All versions":
                log = log[log["model_version"] == pick_v]
            first = log["target_date"].min()
            st.caption(f"Scoring {'all forecasts' if pick_v == 'All versions' else pick_v}"
                       f"{'' if pick_v == 'All versions' else f', in use since {first:%B %-d}'}. "
                       "Each version is scored only on days it actually forecast.")
    if log is not None and not log.empty and (~log["model_version"].astype(str).str.startswith(
            ("v4", "v5", "v6", "v7", "v8", "v9"))).any():
        st.caption("Note on fairness: forecasts made before v4 (through Nov 2026) used the newest "
                   "weather forecast available when the daily job ran, which was usually the "
                   "afternoon before, a few hours after ISO-NE's 10 AM day-ahead deadline. "
                   "Those comparisons favour our model (in a backtest, by about 0.4 percentage "
                   "points of hourly error). From v4 on, the weather used is limited to what was "
                   "published by 10 AM the day before, whenever the job runs.")
    scored = log[log[TARGET].notna()] if log is not None else pd.DataFrame()
    if scored.empty:
        msg = "No scored days yet. Each forecast is checked against actual demand the day after it covers."
        if log is not None and not log.empty:
            msg += f" The first forecast covers {log['target_date'].min():%B %-d}."
        st.info(msg)
        return

    # Score complete days only: a day still in progress would be judged on its
    # hardest hours (overnight and midday) before the evening comes in.
    hours = scored.groupby("target_date")[TARGET].transform("count")
    full = scored[hours >= 23]
    partial_days = sorted(scored.loc[hours < 23, "target_date"].dt.date.unique())
    if full.empty:
        st.info("The first day isn't complete yet. Days are scored once all 24 hours of actual "
                "demand are in.")
    else:
        # Head-to-head on the same hours: ISO-NE's forecast is sometimes missing
        both = full[full["iso_forecast_mw"].notna()]
        inside = (full[TARGET] >= full["pred_lo"]) & (full[TARGET] <= full["pred_hi"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Complete days scored", f"{full['target_date'].nunique()}")
        c2.metric("Our average error", f"{mape(full[TARGET], full['pred']):.2f}%")
        if len(both):
            c3.metric("ISO-NE's average error", f"{mape(both[TARGET], both['iso_forecast_mw']):.2f}%")
        else:
            c3.metric("ISO-NE's average error", "n/a")
        c4.metric("Hours inside 80% range", f"{inside.mean() * 100:.0f}%")
        notes = []
        if len(both) < len(full):
            notes.append(f"ISO-NE's forecast is available for {len(both)} of {len(full)} hours; on "
                         f"those same hours our error was {mape(both[TARGET], both['pred']):.2f}%.")
        if partial_days:
            notes.append("Still in progress, not yet scored: "
                         + ", ".join(f"{d:%b %-d}" for d in partial_days) + ".")
        if notes:
            st.caption(" ".join(notes))
    scored_days = full if not full.empty else scored

    daily = pd.DataFrame({"Ours": mape_by(scored_days, "target_date", "pred"),
                          "ISO-NE": mape_by(scored_days, "target_date", "iso_forecast_mw")})
    long = daily.rename_axis("day").reset_index().melt("day", var_name="Forecast",
                                                       value_name="Error").dropna()
    st.subheader("Daily error")
    draw_chart(alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("day:T", title=None, axis=alt.Axis(format="%b %-d", tickCount="day", labelAngle=0)),
        y=alt.Y("Error:Q", title="Average error (%)"),
        color=alt.Color("Forecast:N", scale=alt.Scale(domain=["Ours", "ISO-NE"], range=[OURS, ISO]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("day:T", format="%b %-d"), "Forecast:N",
                 alt.Tooltip("Error:Q", format=".2f")],
    ).properties(height=260))

    st.subheader("Forecast vs. what happened")
    days = sorted(scored["target_date"].dt.date.unique(), reverse=True)
    pick = st.selectbox("Day", days, format_func=lambda d: f"{d:%A, %B %-d, %Y}")
    comparison_view(scored[scored["target_date"].dt.date == pick], key="cmp_day", height=320)


def page_accuracy():
    page_header("How accurate is it?", eyebrow="One-year backtest")
    metrics, bt = load("metrics.csv"), load("backtest.csv")
    summary = load("backtest_summary.json") or {}
    if metrics is None or bt is None:
        st.info("Backtest results not found. Run `python train_dayahead.py` to create them.")
        return
    metrics = metrics.set_index(metrics.columns[0]).rename_axis("Forecast")
    ours = "Model + calibration (ours)" if "Model + calibration (ours)" in metrics.index \
        else "Ensemble + calibration (ours)"
    iso, naive = ("ISO-NE day-ahead forecast",
                        "Seasonal naive (same hour last week)")
    m = metrics["MAPE (%)"]
    text = (f"Replaying a full year ({summary.get('backtest_start', '?')} to "
            f"{summary.get('backtest_end', '?')}) exactly as it would have run live (retrain, "
            f"forecast the next day, step forward), the model's average hourly error was "
            f"**{m[ours]:.2f}%**, compared with **{m[naive]:.2f}%** for a naive "
            f"\"same as last week\" forecast.")
    if iso in m:
        text += (f" ISO-NE's own day-ahead forecast, built with far more data, averaged "
                 f"**{m[iso]:.2f}%**.")
    if "interval_coverage_pct" in summary:
        text += f" The 80% range contained actual demand in **{summary['interval_coverage_pct']}%** of hours."
    st.markdown(text)

    show = metrics.rename(index={ours: "Our model", "Ensemble (raw)": "Our model, before calibration",
                                 "Model (raw)": "Our model, before calibration",
                                 iso: "ISO-NE's day-ahead forecast", naive: "Naive: same hour last week"})
    order = [r for r in ["Our model", "ISO-NE's day-ahead forecast", "Naive: same hour last week",
                         "Our model, before calibration", "LightGBM", "XGBoost"] if r in show.index]
    st.dataframe(fmt_table(show.loc[order]), width="stretch")

    perfect = load("metrics_perfect_weather.csv")
    if perfect is not None:
        p = perfect.set_index(perfect.columns[0])["MAPE (%)"].get(ours)
        if p is not None:
            st.caption(f"With perfect knowledge of the weather, the same model reaches {p:.2f}%. "
                       f"The difference is the cost of weather-forecast error.")

    if daily_peak_history() is not None:
        st.subheader("Planning buffer")
        st.markdown(
            "Running short of power costs far more than holding a little extra, so planners use a "
            "higher number than the expected peak. The plan-for level here starts from the day's "
            "highest 90th-percentile hour, then adds a margin learned from the previous 90 days: "
            "how far actual peaks landed above that level. The margin also adapts: after a day "
            "when the peak went above the plan it tightens, and after covered days it relaxes "
            "slightly, which keeps it on target through heat waves and cold snaps when misses "
            "come in streaks. Each day is sized using only days already observed, so these "
            "results are out of sample.")
        rows = {}
        for label, r in RISK_LEVELS.items():
            pb = plan_backtest(r)
            if pb:
                rows[label] = {"Target miss rate (%)": r * 100, "Actual miss rate (%)": pb["rate"] * 100,
                               "Average buffer (MW)": pb["avg_buffer"],
                               "Average buffer (%)": pb["avg_buffer_pct"],
                               "Average shortfall on missed days (MW)": pb["avg_shortfall"],
                               "Same miss rate with a fixed buffer (MW)": pb["fixed_buffer"]}
        if rows:
            tbl = pd.DataFrame(rows).T.rename_axis("Accepted risk")
            st.dataframe(tbl.style.format({c: "{:,.0f}" if "MW" in c else "{:.1f}" for c in tbl.columns}),
                         width="stretch")
            st.caption("A miss means the actual daily peak went above the plan-for level. The fixed-buffer "
                       "column shows what a single, same-size cushion every day would need to match that "
                       "miss rate; when it's larger than the average buffer, sizing by uncertainty is "
                       "the more efficient choice.")
        risk_label = st.session_state.get("risk", "1 day in 20")
        pb = plan_backtest(RISK_LEVELS[risk_label])
        if pb:
            d = pb["daily"]
            plot = d.reset_index()
            long = plot.melt("day", ["actual", "expected", "plan"], var_name="series", value_name="MW")
            names = {"actual": "Actual peak", "expected": "Expected peak", "plan": "Plan-for peak"}
            long["series"] = long["series"].map(names)
            dom = list(names.values())
            lines = alt.Chart(long).mark_line(strokeWidth=1.4).encode(
                x=alt.X("day:T", title=None),
                y=alt.Y("MW:Q", title="Daily peak (MW)", scale=alt.Scale(zero=False)),
                color=alt.Color("series:N", scale=alt.Scale(domain=dom, range=[INK, OURS, PEAK]),
                                legend=alt.Legend(orient="top", title=None)),
                strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(
                    domain=dom, range=[[1, 0], [1, 0], [5, 3]]), legend=None),
                tooltip=[alt.Tooltip("day:T", format="%b %-d, %Y"), "series:N",
                         alt.Tooltip("MW:Q", format=",.0f")])
            misses = alt.Chart(plot[plot["exceeded"]]).mark_point(
                color="#B03A2E", size=50, filled=True).encode(
                x="day:T", y="actual:Q",
                tooltip=[alt.Tooltip("day:T", format="%b %-d, %Y", title="Day above plan"),
                         alt.Tooltip("actual:Q", format=",.0f", title="Actual peak"),
                         alt.Tooltip("plan:Q", format=",.0f", title="Plan-for")])
            draw_chart((lines + misses).properties(height=300))
            st.caption(f"Showing the {risk_label.lower()} setting (change it in the sidebar). Red dots "
                       f"mark days when the actual peak went above the plan-for level. The right risk "
                       f"level depends on the cost of a shortfall compared with idle capacity: if running "
                       f"short costs 19 times as much, accepting a miss about one day in 20 is the "
                       f"cost-minimizing choice.")

    st.subheader("Look at any week")
    lo_d, hi_d = bt["target_date"].min().date(), bt["target_date"].max().date()
    wk = st.date_input("Week starting", value=hi_d - pd.Timedelta(days=6),
                       min_value=lo_d, max_value=hi_d - pd.Timedelta(days=6))
    sel = bt[(bt["target_date"].dt.date >= wk) & (bt["target_date"].dt.date < wk + pd.Timedelta(days=7))]
    comparison_view(sel, key="cmp_week")

    st.subheader("Error by hour of day")
    bt["hour"] = bt["time"].dt.hour
    cols = {"Ours": "pred"}
    if "iso_forecast_mw" in bt and bt["iso_forecast_mw"].notna().any():
        cols["ISO-NE"] = "iso_forecast_mw"
    by_hour = pd.DataFrame({k: mape_by(bt, "hour", c) for k, c in cols.items()})
    long = by_hour.rename_axis("hour").reset_index().melt("hour", var_name="Forecast",
                                                          value_name="Error").dropna()
    draw_chart(alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("hour:O", title="Hour of day", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Error:Q", title="Average error (%)"),
        color=alt.Color("Forecast:N", scale=alt.Scale(domain=["Ours", "ISO-NE"], range=[OURS, ISO]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["hour:O", "Forecast:N", alt.Tooltip("Error:Q", format=".2f")],
    ).properties(height=260))
    st.caption("Rooftop solar isn't metered by ISO-NE, so sunny middays show up as lower demand "
               "and are harder to predict. The solar forecast inputs target this.")

    seasons = load("season_metrics.csv")
    if seasons is not None:
        st.subheader("By season")
        seasons = seasons.set_index(seasons.columns[0]).rename_axis("Season").reindex(
            ["Winter", "Spring", "Summer", "Fall"]).dropna(how="all")
        st.dataframe(fmt_table(seasons), width="stretch")


def page_drivers():
    page_header("What drives demand?", eyebrow="Model explainability")
    sv, sf = load("shap_values.npy"), load("shap_features.csv")
    if sv is None or sf is None:
        st.info("Explainability files not found. Run `python train_dayahead.py` with `shap` installed.")
        return
    feat_cols = [c for c in sf.columns if c not in NOT_FEATURES][:sv.shape[1]]
    imp = pd.DataFrame({"Input": [FRIENDLY.get(c, c) for c in feat_cols],
                        "Impact": np.abs(sv).mean(axis=0)}).nlargest(12, "Impact")
    agree = None
    if os.path.exists(f"{DATA}/shap_agreement.txt"):
        with open(f"{DATA}/shap_agreement.txt") as f:
            agree = f.read().strip()
    note = (f" Explained with a companion tree model that matches the forecast model's "
            f"predictions closely (R² = {agree}), since SHAP can't be computed directly for "
            f"linear trees." if agree else "")
    st.markdown("How much each input moves the forecast on a typical hour over the past year "
                "(average absolute SHAP value)." + note)
    draw_chart(alt.Chart(imp).mark_bar(color=OURS).encode(
        x=alt.X("Impact:Q", title="Average effect on the forecast (MW)"),
        y=alt.Y("Input:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300)),
        tooltip=["Input", alt.Tooltip("Impact:Q", format=",.0f")],
    ).properties(height=360))

    sf["Season"] = season_of(sf["time"].dt.month)
    season_scale = alt.Scale(domain=list(SEASON_COLORS), range=list(SEASON_COLORS.values()))
    if "temp_c" in sf:
        st.subheader("Heating and cooling")
        st.markdown("Demand rises on both sides of a mild 15–18 °C: heating on cold days, air "
                    "conditioning on hot ones. The hot side climbs much faster.")
        sample = sf.sample(min(len(sf), 4000), random_state=0)
        draw_chart(alt.Chart(sample).mark_circle(size=12, opacity=0.45).encode(
            x=alt.X("temp_c:Q", title="Forecast temperature (°C, population-weighted)"),
            y=alt.Y(f"{TARGET}:Q", title="Demand (MW)", scale=alt.Scale(zero=False)),
            color=alt.Color("Season:N", scale=season_scale, legend=alt.Legend(orient="top", title=None)),
        ).properties(height=340))

    st.subheader("When the extreme peaks happen")
    top = sf[sf[TARGET] >= sf[TARGET].quantile(0.95)].copy()
    top["Hour"] = top["time"].dt.hour
    if not top.empty:
        weekday = (top["time"].dt.dayofweek < 5).mean() * 100
        share = top["Season"].value_counts(normalize=True).mul(100).round().astype(int)
        mix = ", ".join(f"{s.lower()} {share[s]}%" for s in share.index)
        st.markdown(f"The top 5% of demand hours split {mix}. They cluster in the late afternoon "
                    f"and early evening, and {weekday:.0f}% fall on weekdays.")
        draw_chart(alt.Chart(top).mark_bar().encode(
            x=alt.X("Hour:O", title="Hour of day", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("count():Q", title="Extreme-demand hours"),
            color=alt.Color("Season:N", scale=season_scale, legend=alt.Legend(orient="top", title=None)),
        ).properties(height=260))


# Supply mix: colors validated for adjacent-pair separation in stack order
SUPPLY_ORDER = ["Nuclear", "Hydro", "Solar", "Natural gas", "Wind", "Net imports", "Oil & other"]
SUPPLY_COLORS = ["#eb6834", "#2a78d6", "#eda100", "#6250d6", "#1baf7a", "#e87ba4", "#008300"]


def page_supply():
    page_header("Where the power comes from", eyebrow="Generation mix")
    sup = load("supply.csv")
    if sup is None or sup.empty:
        st.info("Supply data not found yet. Run `python update_supply.py` (or wait for the next "
                "daily GitHub Action run) to pull generation by source from EIA.")
        return
    sources = [c for c in SUPPLY_ORDER if c in sup.columns]
    age = pd.Timestamp.now(tz=TZ).tz_localize(None) - sup["time"].max()
    if age > pd.Timedelta(days=3):
        st.warning(f"Supply data last updated {sup['time'].max():%B %-d}; the automatic refresh "
                   "hasn't succeeded since.")
    last = sup["time"].max().normalize()
    first = sup["time"].min().normalize()
    default = max(first, last - pd.Timedelta(days=6))
    wk = st.date_input("Week starting", value=default.date(), min_value=first.date(),
                       max_value=max(first, last - pd.Timedelta(days=6)).date(), key="supply_week")
    sel = sup[(sup["time"] >= pd.Timestamp(wk)) & (sup["time"] < pd.Timestamp(wk) + pd.Timedelta(days=7))]
    sel = sel.dropna(subset=sources, how="all")
    if sel.empty:
        st.info("No supply data for that week.")
        return

    totals = sel[sources].clip(lower=0).sum()
    share = totals / totals.sum() * 100
    top = share.sort_values(ascending=False)
    peak = sel.loc[sel["demand_mw"].idxmax()] if sel["demand_mw"].notna().any() else None
    lead = (f"For the week of {pd.Timestamp(wk):%B %-d}, **{top.index[0].lower()} supplied "
            f"{top.iloc[0]:.0f}%** of New England's electricity, followed by "
            f"{top.index[1].lower()} ({top.iloc[1]:.0f}%) and {top.index[2].lower()} ({top.iloc[2]:.0f}%).")
    if peak is not None and "Natural gas" in sources:
        pk_total = sum(max(peak[c], 0) for c in sources if pd.notna(peak[c]))
        lead += (f" At the week's peak hour ({peak['time']:%a %-I %p}, {peak['demand_mw']:,.0f} MW), "
                 f"natural gas covered {peak['Natural gas'] / pk_total * 100:.0f}% of supply.")
    st.markdown(lead)

    # The November clock change repeats 1 AM; average the two readings so the
    # stacked chart doesn't pile them on top of each other.
    chart = sel.groupby("time", as_index=False)[sources].mean()
    long = chart.melt("time", sources, var_name="Source", value_name="MW").dropna()
    long["MW"] = long["MW"].clip(lower=0)   # storage charging / net exports are not supply
    long["order"] = long["Source"].map({s: i for i, s in enumerate(SUPPLY_ORDER)})
    color = alt.Color("Source:N", scale=alt.Scale(domain=SUPPLY_ORDER, range=SUPPLY_COLORS),
                      sort=SUPPLY_ORDER, legend=alt.Legend(orient="top", title=None))
    hour_tip = alt.Tooltip("time:T", format="%a %b %-d, %-I %p", title="Hour")
    area = alt.Chart(long).mark_area(stroke="white", strokeWidth=0.5).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%a %b %-d", tickCount="day", labelAngle=0)),
        y=alt.Y("MW:Q", stack="zero", title="Supply (MW)"),
        color=color, order=alt.Order("order:Q"),
        tooltip=[hour_tip, "Source:N", alt.Tooltip("MW:Q", format=",.0f")])
    demand = alt.Chart(sel).mark_line(color=INK, strokeWidth=1.6, strokeDash=[4, 2]).encode(
        x="time:T", y="demand_mw:Q",
        tooltip=[hour_tip, alt.Tooltip("demand_mw:Q", format=",.0f", title="Demand (MW)")])
    draw_chart(alt.layer(area, demand).properties(height=380))
    st.caption("Stacked areas: hourly supply by source. Dashed line: reported demand. Supply and demand "
               "differ slightly because of storage charging and reporting differences. Net imports come "
               "from New York, Québec, and New Brunswick.")

    table = pd.DataFrame({
        "Energy for the week (GWh)": totals / 1000,
        "Share (%)": share,
        "Average (MW)": sel[sources].clip(lower=0).mean(),
    })
    if peak is not None:
        table["At peak hour (MW)"] = [max(peak[c], 0) if pd.notna(peak[c]) else 0 for c in sources]
    table = table.loc[top.index].rename_axis("Source")
    st.dataframe(table.style.format({c: "{:,.1f}" if "GWh" in c or "%" in c else "{:,.0f}"
                                     for c in table.columns}), width="stretch")
    st.caption("Data: U.S. EIA Hourly Electric Grid Monitor (EIA-930), ISO New England. "
               "Solar here is grid-connected generation only; rooftop solar shows up as lower demand.")


def page_method():
    page_header("How it works", eyebrow="Method")
    st.markdown("""
**The question.** How much electricity will New England use tomorrow, hour by hour, and when
will demand peak? Grid operators answer this every morning, and peaks drive capacity costs
that end up on ratepayers' bills.

**The setup.** At about 10 AM each day, the model forecasts all 24 hours of the next day. It
uses only information that exists at that moment:

- calendar facts: hour, weekday, holidays, season
- the **weather forecast** for tomorrow (temperature, dew point, humidity, wind, clouds and
  sunshine) for eight New England cities, weighted by population
- demand through two days ago, plus this morning's demand so far

**Data.** Hourly ISO-NE demand and ISO-NE's own day-ahead forecast come from the U.S. EIA's
EIA-930 API. Weather comes from Open-Meteo's archive of past weather *forecasts*, meaning what
the weather models predicted the day before. Training therefore sees the same forecast error
the live model faces.

**Models.** A single regularized LightGBM model with linear trees: each leaf fits a small linear
trend instead of a constant, so record cold snaps and heat waves aren't flattened. The settings
were fixed in advance, judged on a year not used to choose them, and confirmed on the next
year, where the model beat the previous version in most months with about half the gap between
training and test error. LightGBM quantile models provide the 80% range. A calibration step, using only days already observed, corrects recent
bias and resizes the range so it really covers 80% of hours.

**Planning buffer.** Shortfalls cost far more than spare capacity, so the app also reports a
plan-for peak. It starts from the day's highest 90th-percentile hour, then adds a margin learned
from the previous 90 days of actual peaks, sized so the peak goes above the plan at a chosen
rate (one day in 10, 20 or 50). The margin adapts as it goes, tightening after misses and
relaxing after covered days (adaptive conformal prediction), which holds the miss rate on
target through heat waves and cold snaps. The buffer is larger on uncertain days and smaller on calm ones,
and the expected forecast stays unbiased, so accuracy comparisons remain fair.

**Testing.** A rolling-origin backtest over the most recent year: retrain every 28 days,
forecast each day out of sample, step forward. The benchmarks are a naive "same hour last week"
forecast and ISO-NE's published day-ahead forecast.

**Running live.** A GitHub Action issues tomorrow's forecast every morning and saves it before
the actuals exist, and the Live track record page scores it as the days pass. The models
retrain monthly.

**What changed from version 1.** The first version reported a 1.27% error, but it used the
previous hour's actual demand, a 24-hour average that included the hour being predicted, and
observed rather than forecast weather. That made it a one-hour-ahead nowcast. Rebuilding it as
a true day-ahead forecast raised the error to about 4%, the honest number, and made a fair
comparison with the grid operator possible.
""")
    st.caption("Code: github.com/cathykam2006/Massachusetts-Peak-Electricity-Demand-Forecasting. "
               "Data: U.S. EIA; weather by Open-Meteo.com (CC BY 4.0).")


# ---------------------------------------------------------------------------
PAGES = {
    "Today & tomorrow": page_tomorrow,
    "Live track record": page_track_record,
    "Accuracy": page_accuracy,
    "What drives demand": page_drivers,
    "Where the power comes from": page_supply,
    "How it works": page_method,
}
def data_freshness():
    """Latest forecast issue time and latest supply hour, in Eastern time."""
    parts = []
    lf = load("latest_forecast.csv")
    if lf is not None and "issued_at" in lf and len(lf):
        issued = pd.Timestamp(lf["issued_at"].iloc[0])
        parts.append(f"Latest forecast issued {issued:%b %-d, %Y at %-I:%M %p} ET")
    sup = load("supply.csv")
    if sup is not None and len(sup):
        parts.append(f"Supply data through {sup['time'].max():%b %-d, %-I %p} ET")
    return parts


st.sidebar.markdown(f"<div class='brand'>{BOLT_SVG}<div><b>New England demand forecast</b>"
                    f"<small>Built by Cathy Kam</small></div></div>", unsafe_allow_html=True)
st.sidebar.markdown("<p class='side-label'>Pages</p>", unsafe_allow_html=True)
choice = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed", key="nav")
st.sidebar.radio("Planning risk: how often the actual peak may go above the plan",
                 list(RISK_LEVELS), index=1, key="risk")
sfx = st.sidebar.toggle("Sound effects", value=True, key="sfx")
st.sidebar.markdown("<span class='live'><i></i>Live data, updated every morning</span>",
                    unsafe_allow_html=True)
st.sidebar.caption(
    "Each day from late morning ET (GitHub often starts it later), an automated job pulls the latest grid data from the "
    "U.S. Energy Information Administration and weather forecasts from Open-Meteo, issues "
    "a new forecast, and refreshes this app. No manual updates.")
for line in data_freshness():
    st.sidebar.markdown(f"<p class='fresh'>{line}</p>", unsafe_allow_html=True)
with st.sidebar:
    click_sounds(sfx)
PAGES[choice]()
st.divider()
st.caption("Built by Cathy Kam. Live data from the U.S. EIA (EIA-930) and Open-Meteo.com, "
           "refreshed automatically every morning.")
