"""Chatter-only picker: calls made only from what people are saying and looking up, never from
prices, filings or company numbers. Prices are used only to check the calls afterwards.

It calls the same stocks the main picker locks each day, so the two can be compared head to head,
and it keeps its own locked, hash-chained log (chatter_predictions / chatter_outcomes).

Sources and how far back they go:
- Wikipedia page views (daily, years of history; only companies with an English article)
- Google Trends search interest (weekly pulls go back 5 years; daily for the last 90 days)
- Reddit mentions from ApeWisdom (collected daily since Nov 2026; no history)
- StockTwits bullish/bearish tags (collected daily since Dec 2026; no history)

Only the Wikipedia and search rules can be backtested. Their weights come from fitting on two
years and testing on the latest year (`python -m tracker chatter-backtest`), saved in
data/chatter/weights.json. The Reddit and StockTwits rules keep hand-set weights until enough
live calls are checked to judge them.
"""
import csv
import json
import logging
import math
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from . import config, db, fit, predict

log = logging.getLogger(__name__)

BASE = -0.05
WIKI_WINDOW = 28      # days of prior page views a spike is measured against
TREND_WEEKS = 8       # weeks of prior search interest a spike is measured against
WARMUP = 60
TEST_DAYS = 250
GAP_DAYS = 5
DIR = config.ROOT / "data" / "chatter"
WEIGHTS_PATH = DIR / "weights.json"


def _g(s, k):
    v = s.get(k)
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


# (name, plain English, test, weight_1d, weight_1w, backtestable)
RULES = [
    ("wiki_spike", "Far more people than usual looked up the company on Wikipedia",
     lambda s: (_g(s, "wiki_z") or 0) > 2, -0.2, -0.2, True),
    ("wiki_fading", "Fewer people than usual are looking up the company on Wikipedia",
     lambda s: _g(s, "wiki_z") is not None and _g(s, "wiki_z") < -1, 0.1, 0.1, True),
    ("search_spike", "Google searches for the stock jumped well above their recent level",
     lambda s: (_g(s, "trends_z") or 0) > 2, -0.2, -0.2, True),
    ("search_fading", "Google searches for the stock are below their recent level",
     lambda s: _g(s, "trends_z") is not None and _g(s, "trends_z") < -1, 0.1, 0.1, True),
    ("reddit_spike", "Reddit mentions jumped more than 3x from the day before",
     lambda s: (_g(s, "buzz_jump") or 0) > 3 and (_g(s, "buzz_mentions") or 0) >= 10, -0.2, -0.3, False),
    ("reddit_crowded", "One of the 20 most-mentioned stocks on Reddit",
     lambda s: _g(s, "buzz_rank") is not None and _g(s, "buzz_rank") <= 20, -0.1, -0.15, False),
    ("crowd_euphoric", "Over 85% of tagged StockTwits posts are bullish",
     lambda s: (_g(s, "st_tagged") or 0) >= 10 and (_g(s, "st_bull_ratio") or 0) > 0.85, -0.15, -0.2, False),
    ("crowd_fearful", "Most tagged StockTwits posts are bearish (crowds are often wrong at extremes)",
     lambda s: (_g(s, "st_tagged") or 0) >= 10 and _g(s, "st_bull_ratio") is not None
     and _g(s, "st_bull_ratio") < 0.4, 0.1, 0.1, False),
]
SIGNAL_KEYS = ["wiki_views", "wiki_z", "trends_z", "buzz_mentions", "buzz_jump", "buzz_rank",
               "st_messages", "st_tagged", "st_bull_ratio"]


def start_weights(horizon):
    col = 3 if horizon == "1d" else 4
    return {r[0]: r[col] for r in RULES}


def weights(horizon):
    """Fitted weights for the backtestable rules where a fit exists, hand-set for the rest."""
    w = start_weights(horizon)
    try:
        data = json.loads(WEIGHTS_PATH.read_text())
        w.update(data["horizons"][horizon]["weights"])
    except (OSError, ValueError, KeyError):
        pass
    return w


def predict_one(s, horizon, w=None):
    w = w or weights(horizon)
    logit = BASE
    fired = []
    for name, why, test, *_ in RULES:
        try:
            hit = bool(test(s))
        except Exception:
            hit = False
        if hit and w.get(name, 0) != 0:
            logit += w[name]
            fired.append({"rule": name, "why": why, "weight": w[name]})
    p = 1 / (1 + math.exp(-logit))
    return {"direction": "up" if p >= 0.5 else "down", "prob_up": round(p, 4),
            "confidence": round(abs(p - 0.5) * 2, 4), "reasons": fired}


# ---------- features (no prices) ----------

def _wiki(conn, ticker, idx):
    df = pd.read_sql_query("SELECT date, views FROM wiki_views WHERE ticker=? ORDER BY date", conn,
                           params=(ticker,))
    if df.empty:
        return pd.DataFrame(index=idx, columns=["wiki_views", "wiki_z"], dtype=float)
    v = pd.Series(df["views"].values, index=pd.to_datetime(df["date"]), dtype=float)
    v = v.asfreq("D")
    prior = v.shift(1).rolling(WIKI_WINDOW, min_periods=20)
    z = (v - prior.mean()) / prior.std().replace(0, np.nan)
    # A day's views are published the next day, so a call on day D uses views through D-1.
    out = pd.DataFrame({"wiki_views": v.shift(1), "wiki_z": z.shift(1)})
    return out.reindex(idx)


def _weekly_trends(conn, ticker):
    """Weekly search interest: the 5-year weekly pull, extended with weeks summed from the
    daily table for the most recent months."""
    wk = pd.read_sql_query("SELECT date, interest FROM trends_weekly WHERE ticker=? ORDER BY date",
                           conn, params=(ticker,))
    s = pd.Series(wk["interest"].values, index=pd.to_datetime(wk["date"]), dtype=float)
    d = pd.read_sql_query("SELECT date, interest FROM trends_daily WHERE ticker=? ORDER BY date",
                          conn, params=(ticker,))
    if not d.empty:
        ds = pd.Series(d["interest"].values, index=pd.to_datetime(d["date"]), dtype=float)
        daily_wk = ds.resample("W-SAT").sum(min_count=5)
        daily_wk.index = daily_wk.index - pd.Timedelta(days=6)  # label by the week's Sunday
        if s.empty:
            s = daily_wk.dropna()
    return s.sort_index()


def _trends(conn, ticker, idx):
    s = _weekly_trends(conn, ticker)
    if s.empty:
        return pd.Series(np.nan, index=idx, name="trends_z")
    prior = s.shift(1).rolling(TREND_WEEKS, min_periods=6)
    z = (s - prior.mean()) / prior.std().replace(0, np.nan)
    # A week (Sunday..Saturday) is known once it ends: available from the next Sunday.
    z.index = z.index + pd.Timedelta(days=7)
    return z.reindex(idx, method="ffill", limit=7).rename("trends_z")


def features(conn, ticker):
    days = pd.read_sql_query("SELECT date FROM prices WHERE ticker=? ORDER BY date", conn,
                             params=(config.MARKET_TICKER,))["date"]
    idx = pd.to_datetime(days)
    f = pd.DataFrame(index=idx)
    f = f.join(_wiki(conn, ticker, idx)).join(_trends(conn, ticker, idx))
    bz = pd.read_sql_query("SELECT date, mentions, mentions_prev, rank FROM buzz WHERE ticker=?",
                           conn, params=(ticker,))
    if not bz.empty:
        bz.index = pd.to_datetime(bz.pop("date"))
        f["buzz_mentions"] = bz["mentions"].reindex(idx)
        f["buzz_jump"] = ((bz["mentions"] + 1) / (bz["mentions_prev"].fillna(0) + 1)).reindex(idx)
        f["buzz_rank"] = bz["rank"].reindex(idx)
    st = pd.read_sql_query("SELECT date, messages, bullish, bearish FROM stocktwits_daily WHERE ticker=?",
                           conn, params=(ticker,))
    if not st.empty:
        st.index = pd.to_datetime(st.pop("date"))
        tagged = st["bullish"] + st["bearish"]
        f["st_messages"] = st["messages"].reindex(idx)
        f["st_tagged"] = tagged.reindex(idx)
        f["st_bull_ratio"] = (st["bullish"] / tagged.replace(0, np.nan)).reindex(idx)
    for k in SIGNAL_KEYS:
        if k not in f:
            f[k] = np.nan
    return f


# ---------- history import + backtest ----------

def import_history(conn):
    """Load the CSVs written by scripts/fetch_chatter_history.py into the database."""
    n = 0
    p = DIR / "wiki_views.csv"
    if p.exists():
        with p.open() as fh:
            rows = [(t, d, int(v)) for t, d, v in csv.reader(fh) if d]
        conn.executemany("INSERT OR IGNORE INTO wiki_views VALUES (?,?,?)", rows)
        n += len(rows)
    p = DIR / "wiki_articles.csv"
    if p.exists():
        with p.open() as fh:
            conn.executemany("INSERT OR IGNORE INTO wiki_articles VALUES (?,?,?)",
                             [(t, a, date.today().isoformat()) for t, a, _ in csv.reader(fh)])
    p = DIR / "trends_weekly.csv"
    if p.exists():
        with p.open() as fh:
            rows = [(t, d, float(v)) for t, d, v in csv.reader(fh) if d]
        conn.executemany("INSERT OR IGNORE INTO trends_weekly VALUES (?,?,?)", rows)
        n += len(rows)
    conn.commit()
    return n


def _dataset(conn, tickers):
    bt = [r for r in RULES if r[5]]
    rows = []
    for t in tickers:
        close = pd.read_sql_query("SELECT date, close FROM prices WHERE ticker=? ORDER BY date", conn,
                                  params=(t,))
        if len(close) < WARMUP + 10:
            continue
        c = pd.Series(close["close"].values, index=pd.to_datetime(close["date"]), dtype=float)
        f = features(conn, t).reindex(c.index)
        if f[["wiki_z", "trends_z"]].notna().sum().sum() == 0:
            continue
        fwd = {h: (c.shift(-n) / c - 1).values for h, n in config.HORIZONS.items()}
        recs = f.to_dict("records")
        for i in range(WARMUP, len(f)):
            s = recs[i]
            row = {"ticker": t, "date": f.index[i],
                   "has_wiki": _g(s, "wiki_z") is not None, "has_trends": _g(s, "trends_z") is not None,
                   "wiki_z": _g(s, "wiki_z"), "trends_z": _g(s, "trends_z")}
            for r in bt:
                row[f"r:{r[0]}"] = bool(r[2](s))
            for h in config.HORIZONS:
                row[f"ret:{h}"] = fwd[h][i]
            rows.append(row)
    return pd.DataFrame(rows)


def backtest(conn, tickers=None, save=True):
    """Fit the Wikipedia and search rules on older data and judge them on the latest year."""
    tickers = tickers or [t for t, in conn.execute(
        "SELECT DISTINCT ticker FROM prices") if t not in config.CONTEXT_TICKERS]
    df = _dataset(conn, tickers)
    if df.empty:
        return None
    df = df[df["has_wiki"] | df["has_trends"]]
    days = np.sort(df["date"].unique())
    if len(days) < TEST_DAYS + GAP_DAYS + 120:
        return None
    test_start, train_end = days[-TEST_DAYS], days[-TEST_DAYS - GAP_DAYS]
    bt = [r for r in RULES if r[5]]
    names = [r[0] for r in bt]
    out = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "stocks": int(df["ticker"].nunique()),
           "stocks_wiki": int(df.loc[df["has_wiki"], "ticker"].nunique()),
           "stocks_trends": int(df.loc[df["has_trends"], "ticker"].nunique()),
           "train": [str(pd.Timestamp(days[0]).date()), str(pd.Timestamp(train_end).date())],
           "test": [str(pd.Timestamp(test_start).date()), str(pd.Timestamp(days[-1]).date())],
           "horizons": {}}
    for h in config.HORIZONS:
        col = 3 if h == "1d" else 4
        w0 = np.array([r[col] for r in bt], float)
        g = df[df[f"ret:{h}"].notna() & (df[f"ret:{h}"] != 0)]
        X = g[[f"r:{n}" for n in names]].to_numpy(float)
        y = (g[f"ret:{h}"] > 0).to_numpy(float)
        ret = g[f"ret:{h}"].to_numpy(float)
        m = np.ones(len(y))
        d = g["date"].to_numpy()
        tr, te = d < train_end, d >= test_start
        w, b = fit.fit_weights(X[tr], y[tr], m[tr], w0, BASE, 0.001)
        fitted = fit._score(X[te], y[te], m[te], w, b, ret[te])
        start = fit._score(X[te], y[te], m[te], w0, BASE, ret[te])
        up = float(y[te].mean())
        rules = []
        for j, n in enumerate(names):
            on_tr, on_te = X[tr, j] == 1, X[te, j] == 1
            rules.append({"rule": n, "start": float(w0[j]), "fitted": round(float(w[j]), 4),
                          "fired_train": int(on_tr.sum()), "fired_test": int(on_te.sum()),
                          "up_rate_test": float(y[te][on_te].mean()) if on_te.any() else None,
                          "avg_return_test": float(ret[te][on_te].mean()) if on_te.any() else None})
        # Plain attention buckets: how did stocks do after high vs low attention?
        buckets = []
        for key in ("wiki_z", "trends_z"):
            sub = g[te & g[key].notna().to_numpy()]
            if len(sub) < 200:
                continue
            q = pd.qcut(sub[key], 5, labels=False, duplicates="drop")
            for k, part in sub.groupby(q):
                buckets.append({"signal": key, "fifth": int(k) + 1, "n": int(len(part)),
                                "up_rate": float((part[f"ret:{h}"] > 0).mean()),
                                "median_return": float(part[f"ret:{h}"].median())})
        out["horizons"][h] = {
            "n_train": int(tr.sum()), "n_test": int(te.sum()), "always_up": up, "always_down": 1 - up,
            "start": start, "fitted": fitted, "base": round(float(b), 4),
            "weights": {n: round(float(x), 4) for n, x in zip(names, w)},
            "rules": rules, "buckets": buckets,
            "beats_guessing": bool(fitted["hit_rate"] > max(up, 1 - up)),
        }
    if save:
        DIR.mkdir(parents=True, exist_ok=True)
        WEIGHTS_PATH.write_text(json.dumps(out, indent=1))
    return out


# ---------- live calls ----------

def make_predictions(conn, tickers, today=None, max_stale_days=5):
    today = today or date.today()
    made = 0
    for t in tickers:
        r = conn.execute("SELECT date, close FROM prices WHERE ticker=? ORDER BY date DESC LIMIT 1",
                         (t,)).fetchone()
        if not r or (today - date.fromisoformat(r[0])).days > max_stale_days:
            continue
        as_of, close = r[0], float(r[1])
        f = features(conn, t)
        ts = pd.Timestamp(as_of)
        if ts not in f.index:
            continue
        s = f.loc[ts].to_dict()
        snap = json.dumps({k: (None if _g(s, k) is None else round(_g(s, k), 5)) for k in SIGNAL_KEYS},
                          sort_keys=True)
        for h in config.HORIZONS:
            if conn.execute("SELECT 1 FROM chatter_predictions WHERE as_of=? AND ticker=? AND horizon=?",
                            (as_of, t, h)).fetchone():
                continue
            p = predict_one(s, h)
            row = {"created_at": predict.now_utc(), "as_of": as_of, "ticker": t, "horizon": h,
                   "direction": p["direction"], "prob_up": p["prob_up"], "confidence": p["confidence"],
                   "base_close": round(close, 6), "signals": snap, "reasons": json.dumps(p["reasons"]),
                   "pump_flag": 0}
            prev = db.last_hash(conn, "chatter_predictions")
            row["prev_hash"] = prev
            row["hash"] = db.row_hash(prev, row)
            conn.execute(f"INSERT INTO chatter_predictions ({','.join(row)}) "
                         f"VALUES ({','.join('?' * len(row))})", list(row.values()))
            conn.commit()
            made += 1
    log.info("chatter: locked %d new calls", made)
    return made


def resolve(conn):
    return predict.resolve(conn, "chatter_predictions", "chatter_outcomes")


def summary(conn):
    """What the chatter page shows: scorecard, head-to-head with the main picker, latest calls."""
    out = {"horizons": {}, "latest": [], "rules": [{"rule": r[0], "why": r[1], "backtested": r[5]}
                                                     for r in RULES]}
    for h in config.HORIZONS:
        rows = conn.execute(
            "SELECT c.ticker, c.as_of, c.direction, o.actual_return, o.correct, p.direction AS main_dir "
            "FROM chatter_predictions c JOIN chatter_outcomes o ON o.prediction_id=c.id "
            "LEFT JOIN predictions p ON p.as_of=c.as_of AND p.ticker=c.ticker AND p.horizon=c.horizon "
            "WHERE c.horizon=?", (h,)).fetchall()
        rows = [r for r in rows if r["actual_return"]]
        n = len(rows)
        both = [r for r in rows if r["main_dir"]]
        out["horizons"][h] = {
            "n": n, "right": sum(r["correct"] for r in rows),
            "always_down": sum(r["actual_return"] < 0 for r in rows),
            "buy_calls": sum(r["direction"] == "up" for r in rows),
            "buy_right": sum(r["direction"] == "up" and r["actual_return"] > 0 for r in rows),
            "vs_main": {"n": len(both), "chatter_right": sum(r["correct"] for r in both),
                        "main_right": sum((r["main_dir"] == "up") == (r["actual_return"] > 0)
                                          for r in both)},
        }
    last = conn.execute("SELECT MAX(as_of) FROM chatter_predictions").fetchone()[0]
    if last:
        for r in conn.execute("SELECT * FROM chatter_predictions WHERE as_of=? ORDER BY ticker, horizon",
                              (last,)):
            out["latest"].append({"ticker": r["ticker"], "horizon": r["horizon"],
                                  "direction": r["direction"], "prob_up": r["prob_up"],
                                  "signals": json.loads(r["signals"]), "reasons": json.loads(r["reasons"])})
    out["as_of"] = last
    try:
        out["backtest"] = json.loads(WEIGHTS_PATH.read_text())
    except (OSError, ValueError):
        out["backtest"] = None
    return out
