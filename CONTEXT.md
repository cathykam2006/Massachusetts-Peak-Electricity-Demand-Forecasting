# Context

The words this project uses for its day-ahead forecasting, so code, tests and
docs say the same thing.

**Forecast origin**: the moment a forecast is made as if by an operator: 10 AM
local on D-1 (ISO-NE's day-ahead deadline), for every hour of day D. Every
input must be knowable at the origin. Demand is used through 6 AM on D-1
(`D1_CUTOFF_HOUR`); weather comes from runs published before 10 AM.

**Forecast issue**: producing one day's forecast at the origin, from inputs
already in hand to a forecast ready to publish. Lives in `forecast/issue.py`
(`issue_forecast`). It reads no files, calls no APIs and never reads the clock;
`forecast_tomorrow.py` fetches the inputs and writes the result.

**Provisional forecast**: one issued before the origin on D-1, because GitHub
started a job overnight. It is published, then replaced by the first run after
10 AM. The rule lives in `forecast/schedule.py`.

**Inputs**: what a forecast issue needs, fetched by one of two adapters in
`forecast/inputs.py`: *live* (EIA and Open-Meteo) or *recorded* (saved
snapshots in `tests/fixtures/`).

**Issued forecast**: the result of a successful forecast issue: one row per
real hour of D (23, 24 or 25 on daylight-saving days), with the expected value,
the 80% range, and what it was built from.

**Refusal**: the result of a forecast issue that must not be published, with
its reasons (tomorrow's weather missing, or the sanity check failed). The job
exits with an error and yesterday's files stay as they were.

**Forecast record**: the history of past forecasts: `backtest.csv` (simulated)
and `forecast_log.csv` (live, saved before the actuals exist). Calibration reads
both as one history; a live day overrides a backtest day. Lives in
`forecast/record.py` (`ForecastRecord`).

**Calibration**: the correction applied after the models, from recent errors on
days complete by D-2: half the average bias removed, and the 80% range widened
or narrowed to the coverage it actually achieved.

**Plan-for peak**: the level to plan capacity for, above the expected peak, sized
so the actual peak exceeds it about as often as the chosen risk (1 day in 10, 20
or 50). The rule lives in `forecast/planning.py`; the app only caches and
charts it.
