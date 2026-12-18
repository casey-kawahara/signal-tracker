"""Odds of a big move: the chance a stock closes 15%+ higher (a jump) or 15%+ lower (a drop).

Why this exists (Dec 2026): several stocks we called "likely down" closed 15%+ higher the next
day. Three years of history show those jumps come from the same kind of stock as the 15%+
crashes: fresh runners, beaten-down names, heavy volume, cheap shares. Price data can tell a
big move is coming far better than chance, but barely which way, so flipping those calls to
"up" would make the picker wrong more often. Instead each pick carries its odds of a jump and of
a drop, side by side, and the page lists the best long shots honestly.

This is separate from the up/down rules in model.py and never changes a call.

The odds come from a small logistic model on a handful of plain features (below), fitted with
`python -m tracker bigmove-fit` on about two years and checked on the latest year it never saw.
The saved weights (data/bigmove_weights.json) are then refitted on all the history. Same limits
as fit.py: the stocks are ones picked recently (survivorship bias), and a few unadjusted
reverse splits in the price data are dropped as obvious errors.
"""
import json
import logging
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config, signals

log = logging.getLogger(__name__)

THRESHOLD = 0.15
PATH = config.ROOT / "data" / "bigmove_weights.json"
TARGETS = ("jump_1d", "drop_1d", "jump_1w", "drop_1w")
WARMUP = 30
TEST_DAYS = 250
GAP_DAYS = 5
LAMBDA = 1e-3

FEATURES = [
    ("big_days", "Number of 15%+ days in the past month (capped at 6)"),
    ("swings", "Size of its usual daily swings (log)"),
    ("move", "Size of the last day's move, either way"),
    ("rise", "Size of the last day's rise"),
    ("volume", "Trading volume vs normal"),
    ("under_2", "Price under $2"),
    ("under_1", "Price under $1"),
    ("over_5", "Price $5 or more"),
    ("cheap_runner", "Under $2 and up 10%+ on the day"),
    ("strong_close", "Up 10%+ and closed near the day's high"),
    ("faded", "Up 10%+ but closed near the day's low"),
    ("dilution", "Filed to sell new shares in the past 30 days"),
    ("crash", "Fell 25%+ on the day"),
    ("off_high", "How far below its 20-day high"),
]


def _v(s, k):
    v = s.get(k) if hasattr(s, "get") else None
    if v is None:
        return None
    v = float(v)
    return None if math.isnan(v) else v


def features(s):
    """The model's inputs for one stock-day, from a signals row (dict or Series)."""
    close = _v(s, "close") or 0.0
    r1 = _v(s, "ret_1d") or 0.0
    clv = _v(s, "close_in_range")
    vol20 = _v(s, "vol20")
    return [
        min(_v(s, "big_days20") or 0.0, 6.0) / 6,
        math.log(min(max(vol20, 0.01), 0.5)) if vol20 is not None else math.log(0.05),
        min(abs(r1), 1.0),
        min(max(r1, 0.0), 1.0),
        min(max(_v(s, "volume_z") or 0.0, -2.0), 8.0) / 4,
        float(close < 2),
        float(close < 1),
        float(close >= 5),
        float(close < 2 and r1 > 0.10),
        float(clv is not None and clv > 0.7 and r1 > 0.10),
        float(clv is not None and clv < 0.4 and r1 > 0.10),
        float((_v(s, "dilution_30d") or 0) > 0),
        float(r1 < -0.25),
        min(max(_v(s, "off_high20") or 0.0, 0.0), 1.0),
    ]


_cache = {}


def load(path=None):
    path = path or PATH
    if path not in _cache:
        _cache[path] = json.loads(path.read_text()) if path.exists() else None
    return _cache[path]


def _sig(z):
    return 1 / (1 + np.exp(-z))


def odds(s, saved=None):
    """{"jump_1d": 0.12, "drop_1d": 0.09, ...}, or {} when no weights have been fitted."""
    saved = saved if saved is not None else load()
    if not saved:
        return {}
    x = np.array(features(s))
    out = {}
    for t in TARGETS:
        w = saved["weights"].get(t)
        if w:
            out[t] = round(float(_sig(w["base"] + x @ np.array(w["w"]))), 4)
    return out


def dataset(conn, tickers):
    rows = []
    for t in tickers:
        try:
            f = signals.build(conn, t)
        except Exception as e:
            log.warning("bigmove: skip %s (%s)", t, e)
            continue
        if len(f) < WARMUP + 10:
            continue
        close = f["close"].values.astype(float)
        fwd = {}
        for label, n in config.HORIZONS.items():
            r = np.full(len(f), np.nan)
            r[:-n] = close[n:] / close[:-n] - 1
            fwd[label] = r
        recs = f.to_dict("records")
        for i in range(WARMUP, len(f)):
            s = recs[i]
            r1 = s.get("ret_1d")
            if r1 is not None and abs(r1) > 5:  # unadjusted split, not a real move
                continue
            rows.append({"ticker": t, "date": f.index[i], "x": features(s),
                         **{f"ret:{k}": fwd[k][i] for k in config.HORIZONS}})
    return pd.DataFrame(rows)


def _target(df, t):
    kind, label = t.split("_")
    r = df[f"ret:{label}"]
    ok = r.notna() & (r.abs() < 3)  # drop unadjusted splits
    y = (r >= THRESHOLD) if kind == "jump" else (r <= -THRESHOLD)
    return ok.to_numpy(), y.to_numpy(float)


def fit_logistic(X, y, lam=LAMBDA, iters=3000, lr=0.5):
    p0 = min(max(y.mean(), 1e-4), 1 - 1e-4)
    b, w, n = math.log(p0 / (1 - p0)), np.zeros(X.shape[1]), len(y)
    for _ in range(iters):
        err = (_sig(b + X @ w) - y) / n
        w -= lr * (X.T @ err + 2 * lam * w)
        b -= lr * err.sum()
    return b, w


def auc(y, p):
    """Chance a random real move scores higher than a random non-move (0.5 = no skill)."""
    y = np.asarray(y, bool)
    pos, neg = y.sum(), (~y).sum()
    if not pos or not neg:
        return None
    ranks = pd.Series(p).rank().to_numpy()
    return round(float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg)), 3)


def run(conn, tickers=None, save=True):
    tickers = tickers or [t for t, in conn.execute("SELECT DISTINCT ticker FROM prices")
                          if t not in config.CONTEXT_TICKERS]
    df = dataset(conn, tickers)
    if df.empty:
        return None
    days = np.sort(df["date"].unique())
    if len(days) < TEST_DAYS + GAP_DAYS + 100:
        log.warning("bigmove: not enough history (%d days)", len(days))
        return None
    test_start, train_end = days[-TEST_DAYS], days[-TEST_DAYS - GAP_DAYS]
    X = np.array(df["x"].tolist(), float)
    d = df["date"].to_numpy()
    out = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "threshold": THRESHOLD, "stocks": int(df["ticker"].nunique()),
           "train": [str(pd.Timestamp(days[0]).date()), str(pd.Timestamp(train_end).date())],
           "test": [str(pd.Timestamp(test_start).date()), str(pd.Timestamp(days[-1]).date())],
           "features": [f[0] for f in FEATURES], "weights": {}, "test_check": {}}
    for t in TARGETS:
        ok, y = _target(df, t)
        tr, te = ok & (d < train_end), ok & (d >= test_start)
        b, w = fit_logistic(X[tr], y[tr])
        p = _sig(b + X[te] @ w)
        buckets = []
        for lo, hi in [(0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.15), (0.15, 0.2),
                       (0.2, 0.3), (0.3, 1.01)]:
            m = (p >= lo) & (p < hi)
            if m.sum():
                buckets.append({"range": [lo, min(hi, 1)], "n": int(m.sum()),
                                "predicted": round(float(p[m].mean()), 4),
                                "actual": round(float(y[te][m].mean()), 4)})
        out["test_check"][t] = {"n": int(te.sum()), "base_rate": round(float(y[te].mean()), 4),
                                "auc": auc(y[te], p), "buckets": buckets}
        b_all, w_all = fit_logistic(X[ok], y[ok])  # what live uses: all the history
        out["weights"][t] = {"base": round(float(b_all), 4),
                             "w": [round(float(v), 4) for v in w_all]}
    if save:
        PATH.write_text(json.dumps(out, indent=1))
        _cache.pop(PATH, None)
    return out


def live_check(conn):
    """How the locked odds have done on checked calls: expected vs actual 15%+ moves."""
    rows = conn.execute("SELECT p.horizon, p.signals, o.actual_return FROM predictions p "
                        "JOIN outcomes o ON o.prediction_id = p.id").fetchall()
    out = {}
    for label in config.HORIZONS:
        exp_j = exp_d = act_j = act_d = n = 0
        top = {"n": 0, "jumps": 0, "drops": 0}
        for h, sg, r in rows:
            if h != label:
                continue
            sg = json.loads(sg)
            j, dr = sg.get(f"jump_{label}"), sg.get(f"drop_{label}")
            if j is None or dr is None:
                continue
            n += 1
            exp_j += j
            exp_d += dr
            act_j += r >= THRESHOLD
            act_d += r <= -THRESHOLD
            if j >= LONG_SHOT[label]:
                top["n"] += 1
                top["jumps"] += int(r >= THRESHOLD)
                top["drops"] += int(r <= -THRESHOLD)
        out[label] = {"n": n, "expected_jumps": round(exp_j, 1), "jumps": int(act_j),
                      "expected_drops": round(exp_d, 1), "drops": int(act_d), "long_shots": top}
    return out


# A pick is a "long shot" when its jump odds are at least this (about 5x and 2.5x the usual)
LONG_SHOT = {"1d": 0.10, "1w": 0.20}
