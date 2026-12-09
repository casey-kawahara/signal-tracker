"""One-off probe: how much history do free chatter sources have for our stocks? Prints a report."""
import json
import sqlite3
import time
from datetime import datetime, timezone

import requests

UA = {"User-Agent": "signal-tracker-probe/0.1 (research)"}
c = sqlite3.connect("data/tracker.db")
tickers = [t for t, in c.execute(
    "SELECT ticker FROM selections GROUP BY ticker ORDER BY COUNT(*) DESC LIMIT 12")]
tickers = list(dict.fromkeys(["PLUG", "SNDL", "BBAI", "OPEN", "KOSS"] + tickers))[:15]
print("tickers", tickers)


def get(url, **kw):
    for i in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=30, **kw)
            if r.status_code == 429:
                time.sleep(5 * (i + 1)); continue
            return r
        except Exception as e:
            print("  err", url[:80], e); time.sleep(3)
    return None


# 1) Reddit via Arctic Shift
print("\n== Arctic Shift (Reddit archive) ==")
base = "https://arctic-shift.photon-reddit.com/api"
r = get(f"{base}/posts/search", params={"subreddit": "pennystocks", "limit": 1})
print("reachable:", r and r.status_code, (r.text[:300] if r is not None else ""))
for t in tickers[:8]:
    out = {}
    for sub in ("pennystocks", "wallstreetbets"):
        for kind in ("posts", "comments"):
            for (a, b) in [("2023-12-01", "2024-01-01"), ("2025-06-01", "2025-07-01"), ("2026-11-01", "2026-12-01")]:
                p = {"subreddit": sub, "after": a, "before": b, "limit": 100}
                p["title" if kind == "posts" else "body"] = t
                rr = get(f"{base}/{kind}/search", params=p)
                if rr is not None and rr.ok:
                    try:
                        n = len(rr.json().get("data") or [])
                    except Exception:
                        n = "bad json"
                else:
                    n = (rr.status_code, rr.text[:80]) if rr is not None else "fail"
                out[f"{sub[:4]} {kind[:4]} {a[:7]}"] = n
                time.sleep(1.5)
    print(t, out, flush=True)
# aggregate endpoint (time series) if it exists
rr = get(f"{base}/posts/search/aggregate", params={"aggregate": "created_utc", "frequency": "month",
                                                   "subreddit": "pennystocks", "title": "PLUG",
                                                   "after": "2023-12-01", "before": "2026-12-01"})
print("aggregate:", rr and rr.status_code, rr.text[:400] if rr is not None else "")

# 4) StockTwits history depth
print("\n== StockTwits ==")
rr = get("https://api.stocktwits.com/api/2/streams/symbol/PLUG.json")
if rr is not None and rr.ok:
    m = rr.json().get("messages", [])
    print("messages", len(m), "oldest", m[-1]["created_at"] if m else None)
    mx = m[-1]["id"] if m else None
    for i in range(40):
        rr2 = get("https://api.stocktwits.com/api/2/streams/symbol/PLUG.json", params={"max": mx})
        m2 = rr2.json().get("messages", []) if rr2 is not None and rr2.ok else []
        if not m2:
            print("stopped at page", i, rr2.status_code if rr2 is not None else None); break
        mx = m2[-1]["id"]
        if i % 10 == 9: print("page", i + 1, "oldest", m2[-1]["created_at"], flush=True)
        time.sleep(1)
    # jump far back with a small max id
    rr3 = get("https://api.stocktwits.com/api/2/streams/symbol/PLUG.json", params={"max": 150000000})
    m3 = rr3.json().get("messages", []) if rr3 is not None and rr3.ok else []
    print("jump back:", rr3.status_code if rr3 is not None else None, len(m3), m3[0]["created_at"] if m3 else None)
else:
    print("stocktwits", rr.status_code if rr is not None else "fail")
print("\ndone", datetime.now(timezone.utc).isoformat())
