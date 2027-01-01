"""NYSE hours: which trading day is finished, and whether calls may be locked right now.

GitHub often starts scheduled jobs hours late, so nothing may assume it runs when planned. Two
rules, both based on the clock in New York:
  - a day's prices count only once that session is over (see last_complete_session)
  - calls are locked only between one session's end and the next one's open (see call_session)

`python -m tracker.market` prints due=true when the latest finished session has no calls yet and
they can still be locked. The daily workflow starts many times a day and uses this to run once.
Standard library only, so the check needs no installed packages.
"""
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from . import db

NEW_YORK = ZoneInfo("America/New_York")
OPEN = time(9, 30)
# Closing prices and volume settle for a few minutes after 4 PM. Early closes (1 PM) are treated
# like normal days, which only means waiting longer.
SETTLED = time(16, 30)

# NYSE full-day closures.
NYSE_HOLIDAYS = {
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26",
    "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
    "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
    "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}


def is_trading_day(d):
    return d.weekday() < 5 and d.isoformat() not in NYSE_HOLIDAYS


def _now_ny(now=None):
    return (now or datetime.now(timezone.utc)).astimezone(NEW_YORK)


def last_complete_session(now=None):
    """The latest trading day (ISO date) whose closing prices are final."""
    ny = _now_ny(now)
    d = ny.date()
    if ny.time() < SETTLED:
        d -= timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d.isoformat()


def call_session(now=None, spare_minutes=0):
    """The finished session new calls would be based on, or None while the next one is under way.

    `spare_minutes` also refuses the last minutes before the open, so a run that starts there
    doesn't pick stocks it has no time left to call.
    """
    ny = _now_ny(now)
    later = _now_ny(ny + timedelta(minutes=spare_minutes))
    if any(is_trading_day(t.date()) and OPEN <= t.time() < SETTLED for t in (ny, later)):
        return None
    return last_complete_session(ny)


def calls_due(conn, now=None):
    session = call_session(now, spare_minutes=10)
    return bool(session) and not conn.execute(
        "SELECT 1 FROM predictions WHERE as_of=? LIMIT 1", (session,)).fetchone()


if __name__ == "__main__":
    print(f"due={'true' if calls_due(db.connect()) else 'false'}")
