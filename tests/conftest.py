import os

import numpy as np
import pytest

from forecast.inputs import load_recorded_inputs

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
TZ = "America/New_York"

# scenario -> (target date, hours in that local day)
SCENARIOS = {
    "fall_back_2026_11_01": ("2026-11-01", 25),
    "spring_forward_2026_03_08": ("2026-03-08", 23),
    "ordinary_2026_11_06": ("2026-11-06", 24),
}


def recorded(name):
    """(Inputs, issued_at) for a recorded scenario."""
    return load_recorded_inputs(os.path.join(FIXTURES, name))


class _Fake:
    """Stands in for a fitted LightGBM model: same-hour-last-week demand, shifted."""

    def __init__(self, shift=0.0, level=None):
        self.shift, self.level = shift, level

    def predict(self, X):
        if self.level is not None:
            return np.full(len(X), self.level, dtype=float)
        base = X["load_same_hour_d7"].fillna(X["load_same_hour_d14"])
        return base.to_numpy(dtype=float) + self.shift


def fake_model(level=None, fresh_weather=True, extra_features=()):
    """A model bundle shaped like models/dayahead/bundle.pkl, with exact, fast models.
    No "peak" model, so predictions are exactly last week's same-hour demand."""
    return {
        "models": {"lgb": _Fake(level=level),
                   "q10": _Fake(-500.0, None if level is None else level - 500),
                   "q90": _Fake(500.0, None if level is None else level + 500)},
        "feature_cols": ["hour", "temp_c", "load_same_hour_d7", "load_same_hour_d14",
                         *extra_features],
        "weather_models": ["gfs_seamless", "ecmwf_ifs025", "icon_seamless", "gem_seamless"],
        "weather_lead": "_previous_day2",
        "fresh_weather": fresh_weather,
        "model_version": "test: fake model",
        "trained_through": "2026-01-01",
        "fallback_calibration": {"bias": 0.0, "q": 0.0},
    }


@pytest.fixture
def model():
    return fake_model()


def local_dates(index):
    return index.tz_convert(TZ).tz_localize(None).normalize()
