"""Wikipedia page views: how many people looked up the company's article each day (free,
Wikimedia API, history back to 2015). The article is found through Wikidata's ticker symbol
field, so smaller companies without an English article are skipped."""
import logging
import time
from datetime import date, datetime, timedelta, timezone

import requests

from .. import config

log = logging.getLogger(__name__)
UA = {"User-Agent": "signal-tracker/0.1 (https://github.com/casey-kawahara/signal-tracker)"}
RECHECK_DAYS = 30  # look again for an article that didn't exist


def find_article(ticker):
    q = (f'SELECT ?article WHERE {{ ?item p:P414 ?ex . ?ex pq:P249 "{ticker}" . '
         f'?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> . }} LIMIT 1')
    r = requests.get("https://query.wikidata.org/sparql", params={"query": q, "format": "json"},
                     headers=UA, timeout=30)
    r.raise_for_status()
    b = r.json()["results"]["bindings"]
    return b[0]["article"]["value"].rsplit("/", 1)[-1] if b else ""


def article(conn, ticker):
    row = conn.execute("SELECT article, checked FROM wiki_articles WHERE ticker=?", (ticker,)).fetchone()
    if row and (row[0] or (date.today() - date.fromisoformat(row[1])).days < RECHECK_DAYS):
        return row[0]
    a = find_article(ticker)
    conn.execute("INSERT OR REPLACE INTO wiki_articles VALUES (?,?,?)",
                 (ticker, a, date.today().isoformat()))
    conn.commit()
    return a


def fetch(conn, tickers, days=90):
    if config.OFFLINE:
        from . import synthetic
        return synthetic.wiki(conn, tickers)
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    start = end - timedelta(days=days)
    ok = failed = 0
    for t in tickers:
        try:
            a = article(conn, t)
            if not a:
                continue
            r = requests.get(
                "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
                f"all-access/user/{a}/daily/{start:%Y%m%d}/{end:%Y%m%d}", headers=UA, timeout=30)
            r.raise_for_status()
            rows = [(t, f"{i['timestamp'][:4]}-{i['timestamp'][4:6]}-{i['timestamp'][6:8]}", i["views"])
                    for i in r.json().get("items", [])]
            conn.executemany("INSERT OR REPLACE INTO wiki_views VALUES (?,?,?)", rows)
            conn.commit()
            ok += 1
        except Exception as e:
            log.warning("wiki %s failed: %s", t, e)
            failed += 1
        time.sleep(0.3)
    return ok, failed
