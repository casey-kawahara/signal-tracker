"""Pull past search interest for the chatter-only backtest: Google Trends (weekly, 5 years).
Writes CSVs to data/chatter/.

Run where Google is reachable (the GitHub Actions runner):
    python scripts/fetch_chatter_history.py
Already-fetched tickers are skipped, so it can be re-run to fill gaps after rate limits.
"""
import csv
import sqlite3
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tracker import config  # noqa: E402

OUT = ROOT / "data" / "chatter"
UA = {"User-Agent": "signal-tracker/0.1 (https://github.com/casey-kawahara/signal-tracker)"}


def get(url, **kw):
    for i in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=30, **kw)
            if r.status_code in (429, 503):
                time.sleep(10 * (i + 1))
                continue
            return r
        except requests.RequestException:
            time.sleep(5)
    return None


def done(path):
    if not path.exists():
        return set()
    with path.open() as f:
        return {row[0] for row in csv.reader(f)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(ROOT / "data" / "tracker.db")
    tickers = sorted(t for t, in conn.execute("SELECT DISTINCT ticker FROM prices")
                     if t not in config.CONTEXT_TICKERS)

    # Google Trends, weekly over 5 years
    from pytrends.request import TrendReq
    py = TrendReq(hl="en-US", tz=300, timeout=(10, 30))
    tr_path = OUT / "trends_weekly.csv"
    have = done(tr_path)
    fails = 0
    with tr_path.open("a", newline="") as f:
        w = csv.writer(f)
        for t in tickers:
            if t in have:
                continue
            kw = f"{t} stock"
            try:
                py.build_payload([kw], timeframe="today 5-y", geo="US")
                df = py.interest_over_time()
            except Exception as e:
                print("trends", t, "failed", str(e)[:80], flush=True)
                fails += 1
                if fails >= 8:
                    print("too many trends failures, stopping; re-run to continue")
                    break
                time.sleep(60)
                continue
            fails = 0
            if df is not None and not df.empty:
                for i, v in df[kw].items():
                    w.writerow([t, i.strftime("%Y-%m-%d"), int(v)])
            else:
                w.writerow([t, "", ""])  # mark as tried
            f.flush()
            print("trends", t, 0 if df is None else len(df), flush=True)
            time.sleep(8)


if __name__ == "__main__":
    main()
