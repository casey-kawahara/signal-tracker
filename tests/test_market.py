"""Runs that start late must not use an unfinished trading day (tracker/market.py)."""
import os
import sys
from datetime import date, datetime, time, timedelta, timezone

os.environ["TRACKER_OFFLINE"] = "1"

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from tracker import __main__ as cli  # noqa: E402
from tracker import config, db, market, predict  # noqa: E402
from tracker.sources import prices, synthetic  # noqa: E402


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    synthetic.prices(c, ["AAA", config.MARKET_TICKER], n=200)
    return c


def _utc(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


@pytest.mark.parametrize("now, complete, session", [
    ("2026-12-29T20:15", "2026-12-28", None),          # 3:15 PM in New York: still trading
    ("2026-12-29T21:10", "2026-12-28", None),          # just closed, volume not settled
    ("2026-12-29T21:35", "2026-12-29", "2026-12-29"),
    ("2026-12-30T06:00", "2026-12-29", "2026-12-29"),
    ("2026-12-30T14:25", "2026-12-29", "2026-12-29"),  # 5 minutes before the open
    ("2026-12-30T14:30", "2026-12-29", None),
    ("2026-12-25T18:54", "2026-12-24", "2026-12-24"),  # Christmas
    ("2026-12-27T18:00", "2026-12-24", "2026-12-24"),  # Sunday after a holiday
    ("2026-07-07T13:29", "2026-07-06", "2026-07-06"),  # summer time: opens at 13:30 UTC
    ("2026-07-07T13:30", "2026-07-06", None),
    ("2026-07-07T20:31", "2026-07-07", "2026-07-07"),
])
def test_market_hours(now, complete, session):
    assert market.last_complete_session(_utc(now)) == complete
    assert market.call_session(_utc(now)) == session


def test_calls_are_due_once_per_session(conn):
    done = date.fromisoformat(conn.execute("SELECT MAX(date) FROM prices").fetchone()[0])
    predict.make_predictions(conn, ["AAA"], today=done + timedelta(1))
    night = datetime.combine(done, time(23), tzinfo=market.NEW_YORK)
    assert not market.calls_due(conn, night)
    conn.execute("DROP TRIGGER predictions_no_delete")
    conn.execute("DELETE FROM predictions")
    assert market.calls_due(conn, _utc("2026-12-30T06:00"))
    assert not market.calls_due(conn, _utc("2026-12-30T14:25"))  # too close to the open to finish
    assert not market.calls_due(conn, _utc("2026-12-30T17:00"))


class _FakeYahoo:
    """yfinance stand-in whose last bar is the unfinished Dec 29 session."""
    def Ticker(self, t):
        idx = pd.to_datetime(["2026-12-28", "2026-12-29"])
        bars = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": [2.0, 9.0],
                             "Volume": 5.0}, index=idx)
        return type("T", (), {"history": lambda self, **k: bars})()


@pytest.fixture
def live(tmp_path, monkeypatch):
    """The real (not offline) path, with a fake Yahoo and a clock the test sets."""
    monkeypatch.setattr(config, "OFFLINE", False)
    monkeypatch.setitem(sys.modules, "yfinance", _FakeYahoo())
    c = db.connect(tmp_path / "live.db")

    def at(when):
        monkeypatch.setattr(market, "_now_ny",
                            lambda now=None: (now or _utc(when)).astimezone(market.NEW_YORK))
    return c, at


def test_unfinished_day_is_never_saved_as_a_close(live):
    c, at = live
    at("2026-12-29T20:15")
    prices.fetch(c, ["AAA"])
    assert [r[0] for r in c.execute("SELECT date FROM prices")] == ["2026-12-28"]
    at("2026-12-29T21:35")
    prices.fetch(c, ["AAA"])
    assert [r[0] for r in c.execute("SELECT date FROM prices")] == ["2026-12-28", "2026-12-29"]


def test_run_during_the_session_picks_nothing(live, monkeypatch):
    c, at = live
    scans = []
    monkeypatch.setattr(cli.scanner, "scan", lambda conn, as_of: scans.append(as_of) or [])
    monkeypatch.setattr(cli.scanner, "lock_picks", lambda *a, **k: [])
    for src in ("sec", "reddit", "finra", "trends", "earnings", "news", "stocktwits", "borrow",
                "options"):
        monkeypatch.setattr(getattr(cli, src), "fetch", lambda *a, **k: None)
    at("2026-12-29T20:15")
    assert cli.collect(c) == [] and scans == []
    at("2026-12-29T21:35")
    cli.collect(c)
    assert scans == ["2026-12-29"]
    assert cli.can_lock("2026-12-29") and not cli.can_lock("2026-12-28")
    at("2026-12-30T14:31")  # the market opened while the run was still working
    assert not cli.can_lock("2026-12-29")
