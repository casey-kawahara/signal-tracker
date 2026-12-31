"""Learn from wrong calls: what do they have in common, and which new calls look like them?

learn.py asks whether each rule is right on its own. This module looks at a whole wrong call:
every data point behind it, compared with the calls that turned out right. (Comparing misses only
with other misses would mislead: most misses follow a spike, but so do most of the calls we get right.)

How it works:
- Replay: the rules make a call on each of the last three years' most unusual stock-days (the
  busiest TOP_PER_DAY a day, plus every stock-day really picked), and each call is marked right or
  wrong. Newly checked live days join on every refit.
- Compare: for "up" and "down" calls separately, a penalized logistic fit finds which plain facts
  (CHECKS) go with being wrong once the rules' own odds are accounted for. Only differences between
  calls count: the average call's odds don't move. Without that, the fit mostly learns "small stocks
  usually fall" and cancels nearly every up call, good and bad alike.
- Second look: a new call's odds are moved by what that fit says. An "up" call that looks more like
  past misses than past hits becomes "down". A "down" call can gain or lose confidence but never becomes
  "up": in testing, those flips were right only about half the time.

Guards:
- Walk-forward test: every STEP days the fit is redone using only results known by then and judged
  on the next STEP days. It is switched on only if, in BOTH halves of the test, the up calls it
  cancels rise less often than the ones it keeps (for down calls: only if its confidence separates
  right from wrong better than the rules' own). It is re-tested on every refit, so it switches
  itself off if it stops helping.
- No look-ahead: the saved fit is only used for calls made on or after the last day it learned from,
  so practice replays of past days never see it.
- Checks describe the stock, not the market: a few hundred days is too few to learn market moods.

Same limits as fit.py: the stocks are ones picked recently (survivorship bias), and news, Reddit,
StockTwits, options and borrow cost have too little history to be checked yet.
Run it by hand with `python -m tracker mistakes-fit`; the daily run refits it weekly.
"""
import json
import logging
import math
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from . import config, model, signals

log = logging.getLogger(__name__)

PATH = config.ROOT / "data" / "mistakes.json"
RULE = "miss_check"
WARMUP = 60
TOP_PER_DAY = 25
MAX_RET = 3.0         # bigger "moves" are unadjusted reverse splits in the price data
LAMBDA = 0.01         # pull toward "no correction"
MIN_TRAIN_DAYS = 250
STEP = 60
GAP_DAYS = 6          # so every 1-week result in the training part is known
REFIT_DAYS = 7
MIN_ROWS = 100        # calls needed in one direction before learning from them

# (name, plain description, test on a signals row or a whole table of them). NaN counts as "no".
CHECKS = [
    ("day_up_10", "Up more than 10% on the day", lambda s: s["ret_1d"] > 0.10),
    ("day_up_30", "Up more than 30% on the day", lambda s: s["ret_1d"] > 0.30),
    ("day_down_10", "Down more than 10% on the day", lambda s: s["ret_1d"] < -0.10),
    ("day_quiet", "Moved less than 5% on the day", lambda s: abs(s["ret_1d"]) < 0.05),
    ("week_up", "Up over the past week", lambda s: s["ret_5d"] > 0),
    ("week_up_30", "Up more than 30% in a week", lambda s: s["ret_5d"] > 0.30),
    ("week_down_20", "Down more than 20% in a week", lambda s: s["ret_5d"] < -0.20),
    ("month_up_50", "Up more than 50% in a month", lambda s: s["ret_20d"] > 0.50),
    ("month_down_30", "Down more than 30% in a month", lambda s: s["ret_20d"] < -0.30),
    ("above_average", "Above its 20-day average price", lambda s: s["dist_ma20"] > 0),
    ("rsi_low", "Fell unusually fast (RSI under 30)", lambda s: s["rsi14"] < 30),
    ("rsi_high", "Rose unusually fast (RSI over 70)", lambda s: s["rsi14"] > 70),
    ("closed_high", "Closed near the day's high", lambda s: s["close_in_range"] > 0.7),
    ("closed_low", "Closed near the day's low", lambda s: s["close_in_range"] < 0.3),
    ("climbed_after_open", "Climbed more than 10% after the open", lambda s: s["after_open"] > 0.10),
    ("sold_after_open", "Sold off more than 5% after the open", lambda s: s["after_open"] < -0.05),
    ("gap_up", "Opened more than 10% higher", lambda s: s["gap"] > 0.10),
    ("gap_down", "Opened more than 10% lower", lambda s: s["gap"] < -0.10),
    ("under_1", "Price under $1", lambda s: s["close"] < 1),
    ("under_2", "Price under $2", lambda s: s["close"] < 2),
    ("over_5", "Price $5 or more", lambda s: s["close"] >= 5),
    ("offering", "Share-sale filing in the past 30 days", lambda s: s["dilution_30d"] > 0),
    ("shelf", "Can sell new shares at will (shelf filing)", lambda s: s["shelf_365d"] > 0),
    ("fresh_filing", "New SEC filing in the past 3 days", lambda s: s["filings_3d"] > 0),
    ("insiders", "Insiders buying", lambda s: s["insider_net_30d"] > 0),
    ("reverse_split", "Reverse split in the past 60 days", lambda s: s["reverse_split_60d"] > 0),
    ("earnings_up", "Jumped on earnings", lambda s: s["earnings_move"] > 0.05),
    ("earnings_down", "Fell on earnings", lambda s: s["earnings_move"] < -0.05),
    ("sector_up", "Its sector is up more than 2% this week", lambda s: s["sector_ret_5d"] > 0.02),
    ("sector_down", "Its sector is down more than 2% this week", lambda s: s["sector_ret_5d"] < -0.02),
    ("calm", "Usually calm (daily swings under 4%)", lambda s: s["vol20"] < 0.04),
    ("wild", "Usually wild (daily swings over 10%)", lambda s: s["vol20"] > 0.10),
    ("big_days", "Two or more 15%+ days in the past month", lambda s: s["big_days20"] >= 2),
    ("off_high", "More than 40% below its 20-day high", lambda s: s["off_high20"] > 0.40),
    ("huge_volume", "Extremely heavy trading for this stock", lambda s: s["volume_z"] > 4),
]
NAMES = [c[0] for c in CHECKS]


def _sig(z):
    return 1 / (1 + np.exp(-z))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _row_features(s):
    out = []
    for _, _, test in CHECKS:
        try:
            out.append(float(bool(test(s))))
        except (KeyError, TypeError):  # value missing: treat as "no"
            out.append(0.0)
    return np.array(out)


def dataset(conn, tickers):
    """One row per stock-day that would have caught the scanner's eye: the checks, the rules' odds
    and what happened next."""
    parts = []
    for t in tickers:
        try:
            f = signals.build(conn, t)
        except Exception as e:  # a stock with broken data should not stop the fit
            log.warning("mistakes: skip %s (%s)", t, e)
            continue
        if len(f) < WARMUP + 10:
            continue
        d = pd.DataFrame({f"c:{n}": np.asarray(test(f), float) for n, _, test in CHECKS}, index=f.index)
        close = f["close"].to_numpy(float)
        d["ticker"], d["close"] = t, close
        d["attention"] = f["volume_z"].clip(0, 6) + (f["ret_1d"].abs() / 0.10).clip(0, 3) * 0.5
        for h, n in config.HORIZONS.items():
            r = np.full(len(f), np.nan)
            r[:-n] = close[n:] / close[:-n] - 1
            d[f"ret:{h}"] = r
        parts.append((t, f, d.iloc[WARMUP:]))
    if not parts:
        return pd.DataFrame()
    df = pd.concat([d for _, _, d in parts]).rename_axis("date").reset_index()
    df = df[df["close"] >= config.MIN_PRICE]
    rank = df.groupby("date")["attention"].rank(ascending=False, method="first")
    picked = {(pd.Timestamp(a), t) for a, t in conn.execute("SELECT as_of, ticker FROM selections")}
    is_pick = np.array([k in picked for k in zip(df["date"], df["ticker"])], bool)
    df = df[(rank <= TOP_PER_DAY).to_numpy() | is_pick].copy()
    # Ask the rules only about the days that are kept (the slow part)
    frames = {t: f for t, f, _ in parts}
    rows = [frames[t].loc[d] for t, d in zip(df["ticker"], df["date"])]
    for h in config.HORIZONS:
        df[f"p:{h}"] = [model.predict(s, h)["prob_up"] for s in rows]
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


def _fit_one(X, y, off, lam=LAMBDA, iters=15):
    """Ridge logistic fit of the correction, on top of the rules' own odds (off)."""
    X1 = np.c_[np.ones(len(X)), X]
    R = np.eye(X1.shape[1]) * lam * len(y)
    R[0, 0] = 1e-6 * len(y)
    w = np.zeros(X1.shape[1])
    for _ in range(iters):
        p = _sig(off + X1 @ w)
        H = (X1 * (p * (1 - p))[:, None]).T @ X1 + R
        w -= np.linalg.solve(H, X1.T @ (p - y) + R @ w)
    return w


def _fit(X, y, off):
    out = {}
    for d in ("up", "down"):
        m = (off >= 0) == (d == "up")
        if m.sum() >= MIN_ROWS:
            w = _fit_one(X[m], y[m], off[m])
            w[0] = -float((X[m] @ w[1:]).mean())  # the average call keeps its odds
            out[d] = w
    return out


def _apply(fits, X, off):
    """Corrected odds. An up call may be turned down; a down call stays down."""
    out = off.copy()
    for d, w in fits.items():
        m = (off >= 0) == (d == "up")
        z = off[m] + w[0] + X[m] @ w[1:]
        out[m] = z if d == "up" else np.minimum(z, -0.001)
    return out


def _auc(score, won):
    """Chance that a right call scored higher than a wrong one (0.5 = no better than luck)."""
    a, b = int(won.sum()), int((~won).sum())
    if not a or not b:
        return None
    return float((pd.Series(score).rank().to_numpy()[won].sum() - a * (a + 1) / 2) / (a * b))


def _known(df, h):
    r = df[f"ret:{h}"]
    return df[r.notna() & (r != 0) & (r.abs() < MAX_RET)]


def _arrays(g, h):
    X = g[[f"c:{n}" for n in NAMES]].to_numpy(float)
    ret = g[f"ret:{h}"].to_numpy(float)
    return X, (ret > 0).astype(float), _logit(g[f"p:{h}"].to_numpy(float)), ret, g["date"].to_numpy()


def walk_forward(df, h):
    """Refit every STEP days on the past only, judge on the next STEP days. None if too little data."""
    X, y, off, ret, dates = _arrays(_known(df, h), h)
    days = np.unique(dates)
    if len(days) < MIN_TRAIN_DAYS + 2 * STEP:
        return None
    new = off.copy()
    for i in range(MIN_TRAIN_DAYS, len(days), STEP):
        tr = dates < days[i - GAP_DAYS]
        te = (dates >= days[i]) & (dates <= days[min(i + STEP, len(days)) - 1])
        new[te] = _apply(_fit(X[tr], y[tr], off[tr]), X[te], off[te])
    test_days = days[MIN_TRAIN_DAYS:]
    mid = test_days[len(test_days) // 2]

    def score(m):
        up0, up1, won = off[m] >= 0, new[m] >= 0, y[m] == 1
        r = ret[m]
        kept, cancelled = up0 & up1, up0 & ~up1

        def group(u):
            return {"n": int(u.sum()), "rose": float(won[u].mean()) if u.any() else None,
                    "avg_return": float(r[u].mean()) if u.any() else None}
        return {"from": str(pd.Timestamp(dates[m].min()).date()), "to": str(pd.Timestamp(dates[m].max()).date()),
                "n": int(m.sum()), "rules": float((up0 == won).mean()), "checked": float((up1 == won).mean()),
                "always_down": float((~won).mean()),
                "up_before": group(up0), "up_kept": group(kept), "up_cancelled": group(cancelled),
                "down_auc": [_auc(-off[m][~up0], ~won[~up0]), _auc(-new[m][~up0], ~won[~up0])]}
    halves = [score((dates >= test_days[0]) & (dates < mid)), score(dates >= mid)]
    on = {"up": all(s["up_cancelled"]["n"] >= 30 and s["up_kept"]["n"] >= 30
                    and s["up_kept"]["rose"] > s["up_cancelled"]["rose"] for s in halves),
          "down": all(None not in s["down_auc"] and s["down_auc"][1] > s["down_auc"][0] for s in halves)}
    return {"all": score(dates >= test_days[0]), "halves": halves, "on": on}


def patterns(df, h, min_n=120):
    """How often calls were wrong when each check was true, vs usual, kept only when the gap has
    the same sign in the older and the newer half of the data."""
    X, y, off, _, dates = _arrays(_known(df, h), h)
    days = np.unique(dates)
    older = dates < days[len(days) // 2]
    out = {}
    for d in ("up", "down"):
        m = (off >= 0) == (d == "up")
        wrong = (y == 0) if d == "up" else (y == 1)
        if not (m & older).any() or not (m & ~older).any():
            out[d] = {"n": int(m.sum()), "usual": None, "checks": []}
            continue
        rows = []
        for j, (name, why, _) in enumerate(CHECKS):
            hit = m & (X[:, j] == 1)
            if (hit & older).sum() < min_n / 3 or (hit & ~older).sum() < min_n / 3 or hit.sum() < min_n:
                continue
            gaps = [wrong[hit & p].mean() - wrong[m & p].mean() for p in (older, ~older)]
            if gaps[0] * gaps[1] <= 0:
                continue
            rows.append({"check": name, "why": why, "n": int(hit.sum()),
                         "wrong": round(float(wrong[hit].mean()), 4)})
        usual = float(wrong[m].mean())
        rows.sort(key=lambda r: usual - r["wrong"])
        out[d] = {"n": int(m.sum()), "usual": round(usual, 4), "checks": rows}
    return out


def run(conn, tickers=None, save=True):
    tickers = tickers or [t for t, in conn.execute("SELECT DISTINCT ticker FROM prices")
                          if t not in config.CONTEXT_TICKERS]
    df = dataset(conn, tickers)
    if df.empty:
        return None
    out = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "known_by": str(df["date"].max().date()), "stocks": int(df["ticker"].nunique()),
           "checks": NAMES, "horizons": {}}
    for h in config.HORIZONS:
        test = walk_forward(df, h)
        if test is None:
            log.warning("mistakes: not enough history for %s", h)
            continue
        X, y, off, _, _ = _arrays(_known(df, h), h)
        out["horizons"][h] = {
            "on": test.pop("on"), "test": test, "patterns": patterns(df, h),
            "fits": {d: [round(float(v), 5) for v in w] for d, w in _fit(X, y, off).items()}}
    if not out["horizons"]:
        return None
    if save:
        PATH.write_text(json.dumps(out, indent=1))
    return out


def load(path=None):
    path = path or PATH
    return json.loads(path.read_text()) if path.exists() else None


def refresh(conn, today=None):
    """Weekly refit, called by the daily run before new calls are made."""
    saved, today = load(), today or date.today()
    if saved and saved.get("checks") == NAMES and \
            (today - date.fromisoformat(saved["created_at"][:10])).days < REFIT_DAYS:
        return "up to date"
    r = run(conn)
    if not r:
        return "not enough history yet"
    return ", ".join(f"{h} {d} {'on' if on else 'off'}" for h, v in r["horizons"].items()
                     for d, on in v["on"].items())


def second_look(p, s, as_of, horizon, saved):
    """Adjust one call (from model.predict) by how much it looks like past misses.

    Returns the call unchanged when the check is off, not fitted, or learned from later days."""
    v = ((saved or {}).get("horizons") or {}).get(horizon)
    if not v or not v["on"].get(p["direction"]) or saved.get("checks") != NAMES or as_of < saved["known_by"]:
        return p
    w = v["fits"].get(p["direction"])
    if not w:
        return p
    x = _row_features(s)
    before = float(_logit(p["prob_up"]))
    after = float(_apply({p["direction"]: np.array(w)}, x[None, :], np.array([before]))[0])
    prob = round(1 / (1 + math.exp(-after)), 4)
    if p["direction"] == "down":
        prob = min(prob, 0.4999)
    direction = "up" if prob >= 0.5 else "down"
    flipped = direction != p["direction"]
    shift = round(after - before, 4)
    push = np.array(w[1:]) * x * (1 if shift > 0 else -1)  # checks behind the shift, biggest first
    because = [CHECKS[j][1] for j in np.argsort(-push, kind="stable")[:2] if push[j] > 0]
    reason = {"rule": RULE, "weight": shift, "start_weight": 0, "flipped": flipped, "because": because,
              "why": "Looks like past calls that turned out wrong" if (shift < 0) == (p["direction"] == "up")
              else "Looks like past calls that turned out right"}
    return {**p, "direction": direction, "prob_up": prob, "confidence": round(abs(prob - 0.5) * 2, 4),
            "reasons": p["reasons"] + [reason]}
