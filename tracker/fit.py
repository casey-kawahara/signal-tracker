"""Fit rule weights to past data, and test them on a year the fit never saw.

The hand-set weights in model.RULES are educated guesses. This module asks the data instead:
which weights would have called past moves best? To keep that honest:

- Train / test split by time: weights are fitted on the older data and judged only on the most
  recent TEST_DAYS trading days, with a gap of a week between the two so no 1-week result
  straddles the line.
- Pulled toward the hand-set weights: the fit pays a penalty for moving a weight away from its
  starting value, so a rule that rarely fires stays near its guess. How strong the pull is gets
  chosen on a validation slice carved from the end of the training data, never the test year.
- Rules keep their direction: a weight can shrink to 0 (rule switched off) but never flip, so a
  rule's plain-English meaning on the page stays true.
- Rules with no history (news, StockTwits, options, borrow cost, Reddit, short volume) never fire
  in the past data and keep their hand-set weight.
- The starting lean (BASE, small caps drift down) is fitted too, on the training years only.

The fitted weights are worth switching to only if, on the test year, they beat both the
hand-set weights and the best simple guess (always up / always down); "adopt" in the result
says whether they did. This module never changes live calls by itself. The result is saved to
data/fitted_weights.json. Run it with `python -m tracker fit` (about a minute).

Limits: the stocks are ones the picker chose recently, so stocks that collapsed and delisted
over the past three years are missing (survivorship bias); earnings dates only cover picked
stocks. Treat the test-year numbers as a rough read.
"""
import json
import logging
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config, model, signals

log = logging.getLogger(__name__)

WARMUP = 60
TEST_DAYS = 250          # about a year of trading days
GAP_DAYS = 5             # purge between train and test (the 1-week horizon)
VALID_DAYS = 125         # last half-year of training, used to pick the pull strength
LAMBDAS = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
PATH = config.ROOT / "data" / "fitted_weights.json"


def dataset(conn, tickers):
    """One row per (stock, day): which rules fired, earnings ahead per horizon, forward returns."""
    names = [r[0] for r in model.RULES]
    rows = []
    for t in tickers:
        try:
            f = signals.build(conn, t)
        except Exception as e:  # a stock with broken data should not stop the fit
            log.warning("fit: skip %s (%s)", t, e)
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
            fired = []
            for rule in model.RULES:
                try:
                    fired.append(bool(rule[2](s)))
                except Exception:
                    fired.append(False)
            row = {"ticker": t, "date": f.index[i]}
            row.update({f"r:{n}": v for n, v in zip(names, fired)})
            for label in config.HORIZONS:
                row[f"ea:{label}"] = model.earnings_ahead(s, label)
                row[f"ret:{label}"] = fwd[label][i]
            rows.append(row)
    return pd.DataFrame(rows)


def _matrices(df, label):
    names = [r[0] for r in model.RULES]
    g = df[df[f"ret:{label}"].notna() & (df[f"ret:{label}"] != 0)]
    X = g[[f"r:{n}" for n in names]].to_numpy(float)
    y = (g[f"ret:{label}"] > 0).to_numpy(float)
    m = np.where(g[f"ea:{label}"].to_numpy(bool), model.EARNINGS_DAMPEN, 1.0)
    return g, X, y, m


def _sig(z):
    return 1 / (1 + np.exp(-z))


def fit_weights(X, y, m, w0, base0, lam, iters=4000, lr=0.5):
    """Penalized logistic fit: mean log loss + lam * sum((w - w0)^2), by projected gradient
    descent. A weight may shrink to 0 but never change sign; rules that never fired stay put."""
    w = w0.copy()
    b = base0
    lo = np.where(w0 > 0, 0.0, -np.inf)
    hi = np.where(w0 < 0, 0.0, np.inf)
    lo[w0 == 0] = hi[w0 == 0] = 0.0
    n = len(y)
    for _ in range(iters):
        p = _sig(m * (b + X @ w))
        err = (p - y) * m / n
        gw = X.T @ err + 2 * lam * (w - w0)
        gb = err.sum()
        w = np.clip(w - lr * gw, lo, hi)
        b -= lr * gb
    return w, b


def _score(X, y, m, w, b, ret):
    p = _sig(m * (b + X @ w))
    up = p >= 0.5
    hit = float((up == (y == 1)).mean())
    eps = 1e-9
    loss = float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
    buys = int(up.sum())
    return {"hit_rate": hit, "log_loss": loss, "buy_calls": buys,
            "buy_hit_rate": float((y[up] == 1).mean()) if buys else None,
            "buy_avg_return": float(ret[up].mean()) if buys else None}


def run(conn, tickers=None, save=True):
    tickers = tickers or [t for t, in conn.execute("SELECT DISTINCT ticker FROM prices")
                          if t not in config.CONTEXT_TICKERS]
    df = dataset(conn, tickers)
    if df.empty:
        return None
    days = np.sort(df["date"].unique())
    if len(days) < TEST_DAYS + GAP_DAYS + VALID_DAYS + 100:
        log.warning("fit: not enough history (%d days)", len(days))
        return None
    test_start = days[-TEST_DAYS]
    train_end = days[-TEST_DAYS - GAP_DAYS]
    valid_start = days[-TEST_DAYS - GAP_DAYS - VALID_DAYS]
    names = [r[0] for r in model.RULES]
    out = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "stocks": len(df["ticker"].unique()),
           "train": [str(pd.Timestamp(days[0]).date()), str(pd.Timestamp(train_end).date())],
           "test": [str(pd.Timestamp(test_start).date()), str(pd.Timestamp(days[-1]).date())],
           "horizons": {}}
    for label in config.HORIZONS:
        col = 3 if label == "1d" else 4
        w0 = np.array([r[col] for r in model.RULES], float)
        g, X, y, m = _matrices(df, label)
        d = g["date"].to_numpy()
        ret = g[f"ret:{label}"].to_numpy(float)
        tr, te = d < train_end, d >= test_start
        fit_part, val = d < valid_start, (d >= valid_start) & (d < train_end)
        # Pick the pull strength on the validation half-year
        best = None
        for lam in LAMBDAS:
            w, b = fit_weights(X[fit_part], y[fit_part], m[fit_part], w0, model.BASE, lam)
            s = _score(X[val], y[val], m[val], w, b, ret[val])
            if best is None or s["log_loss"] < best[1]:
                best = (lam, s["log_loss"])
        lam = best[0]
        w, b = fit_weights(X[tr], y[tr], m[tr], w0, model.BASE, lam)
        fitted = _score(X[te], y[te], m[te], w, b, ret[te])
        start = _score(X[te], y[te], m[te], w0, model.BASE, ret[te])
        always_up = float(y[te].mean())
        best_guess = max(always_up, 1 - always_up)
        adopt = fitted["hit_rate"] > start["hit_rate"] and fitted["hit_rate"] >= best_guess
        fired_train = X[tr].sum(0)
        res = {"lambda": lam, "n_train": int(tr.sum()), "n_test": int(te.sum()),
               "always_up": always_up, "always_down": 1 - always_up,
               "start": start, "fitted": fitted, "adopt": bool(adopt),
               "test_fit": {"base": round(float(b), 4),
                            "weights": {n: round(float(x), 4) for n, x in zip(names, w)}},
               "fired_train": {n: int(c) for n, c in zip(names, fired_train)}}
        out["horizons"][label] = res
    if save:
        PATH.write_text(json.dumps(out, indent=1))
    return out

