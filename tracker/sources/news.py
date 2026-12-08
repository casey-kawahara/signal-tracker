"""Company news headlines from Yahoo Finance via yfinance (free, no key).

Yahoo only returns the latest ~20 headlines, so like Reddit this builds up from the day
collection starts and cannot be backtested.
"""
import logging
import re
from datetime import datetime, timezone

from .. import config

log = logging.getLogger(__name__)

GOOD = {"approval", "approved", "approves", "beat", "beats", "record", "contract", "partnership",
        "acquire", "acquires", "acquisition", "awarded", "upgrade", "upgraded", "raises", "raised",
        "breakthrough", "positive", "surge", "surges", "soars", "jumps", "wins", "launch",
        "launches", "profit", "profitable", "buyback", "clearance", "granted", "expands"}
BAD = {"offering", "dilution", "downgrade", "downgraded", "miss", "misses", "lawsuit", "sued",
       "probe", "investigation", "delist", "delisting", "deficiency", "bankruptcy", "chapter",
       "recall", "halt", "halted", "plunge", "plunges", "falls", "tumbles", "loss", "losses",
       "warning", "fails", "failed", "rejects", "rejected", "crl", "default", "resigns", "layoffs",
       "reverse", "fraud", "short"}


def tone(title):
    words = re.findall(r"[a-z']+", (title or "").lower())
    g = sum(w in GOOD for w in words)
    b = sum(w in BAD for w in words)
    return 0.0 if g + b == 0 else (g - b) / (g + b)


def _parse(item):
    """Handle both the newer {"content": {...}} and older flat yfinance shapes."""
    c = item.get("content") or item
    title = c.get("title")
    when = c.get("pubDate") or c.get("displayTime")
    if when:
        ts = datetime.fromisoformat(when.replace("Z", "+00:00"))
    elif c.get("providerPublishTime"):
        ts = datetime.fromtimestamp(int(c["providerPublishTime"]), tz=timezone.utc)
    else:
        return None
    pub = (c.get("provider") or {}).get("displayName") or c.get("publisher") or ""
    url = (c.get("canonicalUrl") or {}).get("url") or c.get("link") or title
    if not title:
        return None
    return ts.astimezone(timezone.utc).isoformat(timespec="seconds"), title, pub, url


def fetch(conn, tickers):
    if config.OFFLINE:
        from . import synthetic
        return synthetic.news(conn, tickers)
    import yfinance as yf

    ok = failed = 0
    for t in tickers:
        try:
            items = yf.Ticker(t).get_news(count=20)
        except Exception as e:
            log.warning("news %s failed: %s", t, e)
            failed += 1
            continue
        rows = []
        for it in items or []:
            p = _parse(it)
            if p:
                rows.append((t, p[0], p[1], p[2], p[3], tone(p[1])))
        conn.executemany("INSERT OR IGNORE INTO news VALUES (?,?,?,?,?,?)", rows)
        conn.commit()
        log.info("news %s: %d headlines", t, len(rows))
        ok += 1
    return ok, failed
