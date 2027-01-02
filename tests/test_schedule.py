"""Tests for when the daily job issues, replaces or skips a forecast (forecast/schedule.py)."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
import requests

import forecast_tomorrow
from forecast import data
from forecast.schedule import needs_forecast, outage_is_harmless

ET = ZoneInfo("America/New_York")
NIGHT = datetime(2027, 1, 2, 2, 3, tzinfo=ET)
AFTERNOON = datetime(2027, 1, 2, 16, 49, tzinfo=ET)


def published(tmp_path, target, issued_at):
    path = tmp_path / "latest_forecast.csv"
    path.write_text(f"period_utc,target_date,issued_at\nx,{target},{issued_at}\n")
    return str(path)


@pytest.mark.parametrize("target, issued_at, now, expected", [
    ("2027-01-02", "2027-01-01T16:00-05:00", NIGHT, True),       # nothing for tomorrow yet
    ("2027-01-03", "2027-01-02T01:00-05:00", NIGHT, False),      # provisional, still night
    ("2027-01-03", "2027-01-02T02:03-05:00", AFTERNOON, True),   # provisional -> replace
    ("2027-01-03", "2027-01-02T10:41-05:00", AFTERNOON, False),  # final
])
def test_needs_forecast(tmp_path, target, issued_at, now, expected):
    assert needs_forecast(now, published(tmp_path, target, issued_at)) is expected


def test_outage_matters_only_when_tomorrow_would_have_no_forecast(tmp_path):
    none_yet = published(tmp_path, "2027-01-02", "2027-01-01T16:00-05:00")
    assert outage_is_harmless(NIGHT, none_yet)
    assert not outage_is_harmless(AFTERNOON, none_yet)
    provisional = published(tmp_path, "2027-01-03", "2027-01-02T02:03-05:00")
    assert outage_is_harmless(AFTERNOON, provisional)


class _Response:
    def __init__(self, status):
        self.status_code, self.text = status, "error"


@pytest.mark.parametrize("status, is_outage", [(504, True), (403, False)])
def test_only_outages_count_as_source_unavailable(monkeypatch, status, is_outage):
    """A rejected request (e.g. a bad API key) must still fail the job."""
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Response(status))
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError) as e:
        data._get("https://example.test", {}, retries=2)
    assert isinstance(e.value, data.SourceUnavailable) is is_outage


@pytest.mark.parametrize("harmless", [True, False])
def test_job_fails_on_an_outage_only_when_it_matters(monkeypatch, tmp_path, harmless):
    def down(*a):
        raise data.SourceUnavailable("EIA is down")
    out = tmp_path / "output"
    monkeypatch.setenv("EIA_API_KEY", "test")
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr(forecast_tomorrow.joblib, "load", lambda p: {})
    monkeypatch.setattr(forecast_tomorrow, "fetch_live_inputs", down)
    monkeypatch.setattr(forecast_tomorrow, "outage_is_harmless", lambda *a: harmless)
    if harmless:
        forecast_tomorrow.main()
        assert "deferred=true" in out.read_text()
    else:
        with pytest.raises(data.SourceUnavailable):
            forecast_tomorrow.main()
