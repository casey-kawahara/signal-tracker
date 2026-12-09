"""Cost to borrow shares for shorting, from Interactive Brokers' free public stock-loan file
(FTP, user "shortstock", no password). A high fee means shares are scarce and short sellers
are paying up to bet against the stock. Snapshot only, so it builds up from the first run.
"""
import ftplib
import io
import logging

from .. import config

log = logging.getLogger(__name__)
HOSTS = ("ftp2.interactivebrokers.com", "ftp3.interactivebrokers.com")


def parse(text):
    """{symbol: (fee_rate_pct, shares_available)} from the pipe-delimited usa.txt."""
    out, cols = {}, None
    for line in text.splitlines():
        if line.startswith("#SYM"):
            cols = [c.strip().lstrip("#").upper() for c in line.split("|")]
            continue
        if line.startswith("#") or not cols:
            continue
        row = dict(zip(cols, line.split("|")))
        sym = (row.get("SYM") or "").strip().upper()
        if not sym:
            continue
        try:
            fee = float(row.get("FEERATE") or "nan")
        except ValueError:
            fee = float("nan")
        avail = (row.get("AVAILABLE") or "").strip().lstrip(">")
        try:
            avail = float(avail)
        except ValueError:
            avail = float("nan")
        out[sym] = (fee, avail)
    return out


def _download():
    last = None
    for host in HOSTS:
        try:
            ftp = ftplib.FTP(host, timeout=60)
            ftp.login("shortstock", "")
            buf = io.BytesIO()
            ftp.retrbinary("RETR usa.txt", buf.write)
            ftp.quit()
            return buf.getvalue().decode("utf-8", "replace")
        except Exception as e:
            last = e
            log.warning("IBKR short-stock file from %s failed: %s", host, e)
    raise RuntimeError(f"stock-loan file unavailable: {last}")


def fetch(conn, tickers, today):
    if config.OFFLINE:
        from . import synthetic
        return synthetic.borrow(conn, tickers, today)
    table = parse(_download())
    ok = failed = 0
    for t in tickers:
        if t.upper() not in table:
            failed += 1
            continue
        fee, avail = table[t.upper()]
        conn.execute("INSERT OR REPLACE INTO borrow VALUES (?,?,?,?)",
                     (t, today, None if fee != fee else fee, None if avail != avail else avail))
        ok += 1
    conn.commit()
    return ok, failed
