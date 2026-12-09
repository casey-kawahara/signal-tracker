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
    for kind in ("posts", "comments"):
        for (a, b) in [("2023-12-01", "2024-01-01"), ("2025-06-01", "2025-07-01"), ("2026-11-01", "2026-12-01")]:
            p = {"subreddit": "pennystocks,wallstreetbets,stocks,smallstreetbets", "after": a, "before": b,
                 "limit": 100}
            p["title" if kind == "posts" else "body"] = t
            rr = get(f"{base}/{kind}/search", params=p)
            n = None
            if rr is not None and rr.ok:
                try:
                    n = len(rr.json().get("data", []))
                except Exception:
                    n = "bad json"
            else:
                n = rr.status_code if rr is not None else "fail"
                if rr is not None: print("   ", kind, rr.text[:200])
            out[f"{kind[:4]} {a[:7]}"] = n
            time.sleep(1)
    print(t, out)
# aggregate endpoint (time series) if it exists
rr = get(f"{base}/posts/search/aggregate", params={"aggregate": "created_utc", "frequency": "month",
                                                   "subreddit": "pennystocks", "title": "PLUG",
                                                   "after": "2023-12-01", "before": "2026-12-01"})
print("aggregate:", rr and rr.status_code, rr.text[:400] if rr is not None else "")

# 2) Wikipedia page views via Wikidata ticker lookup
print("\n== Wikipedia page views ==")
for t in tickers:
    q = f'SELECT ?item ?article WHERE {{ ?item p:P414 ?ex . ?ex pq:P249 "{t}" . ' \
        f'?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> . }} LIMIT 3'
    rr = get("https://query.wikidata.org/sparql", params={"query": q, "format": "json"})
    arts = []
    if rr is not None and rr.ok:
        arts = [b["article"]["value"].rsplit("/", 1)[-1] for b in rr.json()["results"]["bindings"]]
    if not arts:
        print(t, "no article found"); continue
    a = arts[0]
    pv = get(f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{a}/daily/20231201/20261201")
    if pv is not None and pv.ok:
        items = pv.json().get("items", [])
        views = [i["views"] for i in items]
        print(t, a, "days", len(items), "first", items[0]["timestamp"][:8] if items else None,
              "median/day", sorted(views)[len(views) // 2] if views else None)
    else:
        print(t, a, "pageviews", pv.status_code if pv is not None else "fail")
    time.sleep(1)

# 3) Google Trends 5y weekly
print("\n== Google Trends ==")
try:
    from pytrends.request import TrendReq
    tr = TrendReq(hl="en-US", tz=0)
    for t in tickers[:5]:
        try:
            tr.build_payload([f"{t} stock"], timeframe="today 5-y")
            df = tr.interest_over_time()
            print(t, "weeks", len(df), "nonzero", int((df.iloc[:, 0] > 0).sum()) if len(df) else 0)
        except Exception as e:
            print(t, "err", str(e)[:120])
        time.sleep(5)
except Exception as e:
    print("pytrends", e)

# 4) StockTwits history depth
print("\n== StockTwits ==")
rr = get("https://api.stocktwits.com/api/2/streams/symbol/PLUG.json")
if rr is not None and rr.ok:
    m = rr.json().get("messages", [])
    print("messages", len(m), "oldest", m[-1]["created_at"] if m else None)
    mx = m[-1]["id"] if m else None
    rr2 = get("https://api.stocktwits.com/api/2/streams/symbol/PLUG.json", params={"max": mx})
    m2 = rr2.json().get("messages", []) if rr2 is not None and rr2.ok else []
    print("paged back:", len(m2), "oldest", m2[-1]["created_at"] if m2 else None)
else:
    print("stocktwits", rr.status_code if rr is not None else "fail")
print("\ndone", datetime.now(timezone.utc).isoformat())
