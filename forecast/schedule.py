"""
schedule.py — does this run of the daily job need to issue a forecast?

GitHub starts scheduled jobs hours late, so the evening slots often land after
midnight, when "tomorrow" is already the next day. At 2 AM most of that morning's
weather runs and the 6 AM demand reading don't exist yet. A forecast issued before
the forecast origin (10 AM ET) is therefore PROVISIONAL: worth publishing in case
GitHub starts nothing later, but replaced by the first run after 10 AM.

Standard library only: the workflow runs this before installing anything.

    python -m forecast.schedule      # prints "issue" or "skip"
"""

import csv
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import config as C

ORIGIN_HOUR = 10   # local; ISO-NE's day-ahead deadline (see CONTEXT.md)


def before_origin(now):
    """True if a forecast issued at `now` (tz-aware) would only be provisional."""
    return now.astimezone(ZoneInfo(C.TZ)).hour < ORIGIN_HOUR


def issued_for_tomorrow(now, path):
    """When the published forecast for tomorrow was issued, or None if there isn't one."""
    tomorrow = (now.astimezone(ZoneInfo(C.TZ)).date() + timedelta(days=1)).isoformat()
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["target_date"][:10] == tomorrow:
                return datetime.fromisoformat(row["issued_at"])
    return None


def needs_forecast(now, path):
    """Issue if tomorrow has no forecast, or only a provisional one that can now be replaced."""
    issued = issued_for_tomorrow(now, path)
    if issued is None:
        return True
    return before_origin(issued) and not before_origin(now)


def outage_is_harmless(now, path):
    """If a data source is down: nothing is lost when it's still before the origin (later
    slots will try again) or when tomorrow already has a provisional forecast."""
    return before_origin(now) or issued_for_tomorrow(now, path) is not None


if __name__ == "__main__":
    latest = os.path.join(C.DATA_DIR, "latest_forecast.csv")
    print("issue" if needs_forecast(datetime.now(ZoneInfo(C.TZ)), latest) else "skip")
