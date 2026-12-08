"""Earnings report dates from Yahoo Finance via yfinance (free, no key).

Stores each report as the first trading session that can react to it: a report before noon
New York time moves that day's price, a report after the close moves the next session's.
"""
import logging
from datetime import date, datetime, timedelta

from .. import config

log = logging.getLogger(__name__)


def react_date(ts):
    """First weekday session that trades on a report released at timestamp ts."""
    d = ts.date() if hasattr(ts, "date") else ts
    if getattr(ts, "hour", 0) >= 12:
        d = d + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def fetch(conn, tickers):
    if config.OFFLINE:
        from . import synthetic
        return synthetic.earnings(conn, tickers)
    import yfinance as yf

    ok = failed = 0
    now = datetime.now().isoformat(timespec="seconds")
    for t in tickers:
        rows = []
        tk = yf.Ticker(t)
        try:
            df = tk.get_earnings_dates(limit=16)
        except Exception as e:  # Yahoo page changed, or no coverage
            log.warning("earnings dates %s failed: %s", t, e)
            df = None
        if df is not None and not df.empty:
            for ts, r in df.iterrows():
                ts = ts.tz_convert("America/New_York") if ts.tzinfo else ts
                rows.append((t, react_date(ts).isoformat(), ts.date().isoformat(),
                             _num(r.get("EPS Estimate")), _num(r.get("Reported EPS")),
                             _num(r.get("Surprise(%)")), now))
        else:  # fall back to the next scheduled date only
            try:
                cal = tk.calendar or {}
                for d in cal.get("Earnings Date", [])[:1]:
                    if isinstance(d, date):
                        rows.append((t, react_date(d).isoformat(), d.isoformat(),
                                     _num(cal.get("Earnings Average")), None, None, now))
            except Exception as e:
                log.warning("earnings calendar %s failed: %s", t, e)
        if not rows:
            failed += 1
            continue
        conn.executemany("INSERT OR REPLACE INTO earnings VALUES (?,?,?,?,?,?,?)", rows)
        conn.commit()
        log.info("earnings %s: %d dates", t, len(rows))
        ok += 1
    return ok, failed
