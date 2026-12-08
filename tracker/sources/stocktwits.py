"""StockTwits: how many recent posts traders tagged Bullish vs Bearish (free public API, no key).

The public stream returns the latest 30 messages per symbol, so this is a daily snapshot that
builds up from the day collection starts. StockTwits sometimes blocks cloud servers; when it
does, the rules that use it simply don't fire.
"""
import logging
import time
from datetime import datetime, timedelta, timezone

import requests

from .. import config

log = logging.getLogger(__name__)
URL = "https://api.stocktwits.com/api/2/streams/symbol/{}.json"


def summarize(messages, now=None):
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=1)
    n = bull = bear = 0
    for m in messages:
        try:
            ts = datetime.fromisoformat(m["created_at"].replace("Z", "+00:00"))
        except (KeyError, ValueError):
            continue
        if ts < cutoff:
            continue
        n += 1
        s = ((m.get("entities") or {}).get("sentiment") or {}).get("basic")
        bull += s == "Bullish"
        bear += s == "Bearish"
    return n, bull, bear


def fetch(conn, tickers, today):
    if config.OFFLINE:
        from . import synthetic
        return synthetic.stocktwits(conn, tickers, today)
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0 (signal-tracker personal research)"
    ok = failed = 0
    for t in tickers:
        try:
            r = s.get(URL.format(t), timeout=20)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            log.warning("stocktwits %s failed: %s", t, e)
            failed += 1
            if failed >= 3 and ok == 0:  # blocked: don't hammer it
                return ok, len(tickers) - ok
            continue
        n, bull, bear = summarize(data.get("messages", []))
        watchers = (data.get("symbol") or {}).get("watchlist_count")
        conn.execute("INSERT OR REPLACE INTO stocktwits_daily VALUES (?,?,?,?,?,?)",
                     (t, today, n, bull, bear, watchers))
        ok += 1
        time.sleep(1)
    conn.commit()
    return ok, failed
