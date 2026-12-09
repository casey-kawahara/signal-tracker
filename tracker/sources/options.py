"""Options activity from Yahoo Finance via yfinance (free, no key): volume and open interest
for the two nearest expiries. Volume well above open interest means fresh bets are being
placed. Many small stocks have no options; those are skipped. Snapshot only.
"""
import logging

from .. import config

log = logging.getLogger(__name__)


def _sum(df, col):
    if df is None or col not in df:
        return 0.0
    return float(df[col].fillna(0).sum())


def fetch(conn, tickers, today):
    if config.OFFLINE:
        from . import synthetic
        return synthetic.options(conn, tickers, today)
    import yfinance as yf
    ok = failed = 0
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            exps = list(tk.options or [])[:2]
            if not exps:
                continue  # no listed options: nothing to record, not a failure
            cv = pv = coi = poi = 0.0
            for e in exps:
                ch = tk.option_chain(e)
                cv += _sum(ch.calls, "volume")
                pv += _sum(ch.puts, "volume")
                coi += _sum(ch.calls, "openInterest")
                poi += _sum(ch.puts, "openInterest")
        except Exception as e:
            log.warning("options %s failed: %s", t, e)
            failed += 1
            continue
        conn.execute("INSERT OR REPLACE INTO options_daily VALUES (?,?,?,?,?,?)",
                     (t, today, cv, pv, coi, poi))
        ok += 1
    conn.commit()
    return ok, failed
