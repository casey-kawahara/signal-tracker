"""Rule-based predictor. Each rule nudges the odds of the stock closing higher.

Kept deliberately simple and readable so it is clear why each call was made.
The weights below are starting points: learn.py reweights them each day from how each rule's
past calls turned out. The backtest reports how each rule did on past data.
"""
import math

import numpy as np

BASE = -0.05  # small caps drift down on average


def _ok(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def _get(s, k):
    v = s.get(k) if hasattr(s, "get") else s[k]
    if v is None:
        return None
    v = float(v)
    return None if np.isnan(v) else v


def is_pump(s):
    """A buzz or volume spike with a big price jump and no filing behind it."""
    buzz = any((_get(s, k) or 0) > 2 for k in ("mentions_z", "trends_z")) or \
        (_get(s, "volume_z") or 0) > 3 or \
        ((_get(s, "mention_jump") or 0) > 3 and (_get(s, "mentions") or 0) >= 10)
    jump = (_get(s, "ret_1d") or 0) > 0.10 or (_get(s, "ret_5d") or 0) > 0.30
    no_news = (_get(s, "filings_3d") or 0) == 0 and (_get(s, "news_count") or 0) == 0
    return buzz and jump and no_news


def squeeze_setup(s):
    """Heavily shorted, small float, and buyers showing up: shorts may be forced to buy back."""
    fl = _get(s, "float_shares")
    return ((_get(s, "short_pct_float") or 0) > 0.20 and fl is not None and fl < 30e6
            and (_get(s, "volume_z") or 0) > 1 and (_get(s, "ret_1d") or 0) > 0)


# (name, description, test(signals) -> bool, weight_1d, weight_1w)
RULES = [
    ("pump_pattern", "Buzz or volume spike plus a price jump with no news or filing behind it",
     is_pump, -0.5, -0.8),
    ("overextended", "Up more than 30% in 5 days",
     lambda s: (_get(s, "ret_5d") or 0) > 0.30, -0.3, -0.5),
    ("capitulation", "Down more than 25% in 5 days on heavy volume",
     lambda s: (_get(s, "ret_5d") or 0) < -0.25 and (_get(s, "volume_z") or 0) > 1, 0.3, 0.3),
    ("dilution", "Offering or share-sale filing in the last 30 days",
     lambda s: (_get(s, "dilution_30d") or 0) > 0, -0.3, -0.5),
    ("reverse_split", "Reverse split in the last 60 days",
     lambda s: (_get(s, "reverse_split_60d") or 0) > 0, -0.3, -0.5),
    ("insider_buying", "Insiders bought more shares than they sold in the last 30 days",
     lambda s: (_get(s, "insider_net_30d") or 0) > 0 and (_get(s, "insider_buys_30d") or 0) > 0,
     0.2, 0.4),
    ("uptrend", "Above its 20-day average and up over 20 days",
     lambda s: (_get(s, "dist_ma20") or 0) > 0 and (_get(s, "ret_20d") or 0) > 0, 0.15, 0.2),
    ("downtrend", "Below its 20-day average and down over 20 days",
     lambda s: (_get(s, "dist_ma20") or 0) < 0 and (_get(s, "ret_20d") or 0) < 0, -0.15, -0.2),
    ("oversold", "RSI below 25",
     lambda s: _ok(_get(s, "rsi14")) and _get(s, "rsi14") < 25, 0.2, 0.15),
    ("overbought", "RSI above 80",
     lambda s: _ok(_get(s, "rsi14")) and _get(s, "rsi14") > 80, -0.2, -0.25),
    ("buzz_with_news", "Reddit buzz rising with positive tone and a fresh filing behind it",
     lambda s: max(_get(s, "mentions_z") or 0, (_get(s, "mention_jump") or 0) - 0.5) > 1.5 and (_get(s, "sentiment") or 0) > 0.2
     and (_get(s, "filings_3d") or 0) > 0, 0.2, 0.1),
    ("short_pressure", "Short-sale share of volume spiking while the price rises",
     lambda s: (_get(s, "short_ratio_z") or 0) > 2 and (_get(s, "ret_1d") or 0) > 0, 0.15, 0.1),
    # Market mood: small stocks tend to move together
    ("market_tailwind", "Small caps as a group (IWM) are above their 20-day average and up this week",
     lambda s: (_get(s, "mkt_dist_ma20") or 0) > 0 and (_get(s, "mkt_ret_5d") or 0) > 0.01, 0.1, 0.15),
    ("market_headwind", "Small caps as a group (IWM) are below their 20-day average and down this week",
     lambda s: (_get(s, "mkt_dist_ma20") or 0) < 0 and (_get(s, "mkt_ret_5d") or 0) < -0.01, -0.1, -0.15),
    ("fear_spike", "The VIX fear index is up more than 25% in a week",
     lambda s: (_get(s, "vix_chg_5d") or 0) > 0.25, -0.1, -0.1),
    # Catalysts: stocks often keep drifting the way they moved on earnings
    ("earnings_pop", "Reported earnings in the last 3 sessions and jumped more than 5% on it",
     lambda s: (_get(s, "earnings_move") or 0) > 0.05, 0.25, 0.3),
    ("earnings_drop", "Reported earnings in the last 3 sessions and fell more than 5% on it",
     lambda s: (_get(s, "earnings_move") or 0) < -0.05, -0.25, -0.3),
    # News: a move with a real headline behind it is less likely to fade than pure hype
    ("news_backed_move", "Jumped more than 10% with a fresh, not-negative news headline behind it",
     lambda s: (_get(s, "ret_1d") or 0) > 0.10 and (_get(s, "news_count") or 0) > 0
     and (_get(s, "news_tone") or 0) >= 0, 0.15, 0.1),
    ("good_news", "Fresh headlines read clearly positive (approval, contract, beat, upgrade)",
     lambda s: (_get(s, "news_count") or 0) > 0 and (_get(s, "news_tone") or 0) > 0.3, 0.15, 0.15),
    ("bad_news", "Fresh headlines read clearly negative (offering, lawsuit, miss, downgrade)",
     lambda s: (_get(s, "news_count") or 0) > 0 and (_get(s, "news_tone") or 0) < -0.3, -0.2, -0.3),
    # Float and short interest
    ("squeeze_setup", "Over 20% of the float sold short, under 30M shares float, rising on heavy volume",
     squeeze_setup, 0.2, 0.2),
    # StockTwits crowd
    ("crowd_euphoric", "Over 90% of StockTwits posts bullish after a 20%+ week run-up",
     lambda s: (_get(s, "st_tagged") or 0) >= 15 and (_get(s, "st_bull_ratio") or 0) > 0.9
     and (_get(s, "ret_5d") or 0) > 0.2, -0.15, -0.2),
    # Dilution: a shelf registration lets the company sell new shares at any time
    ("shelf_ready", "Has a shelf registration (S-3) from the past year, so it can sell new shares at will",
     lambda s: (_get(s, "shelf_365d") or 0) > 0 and (_get(s, "dilution_30d") or 0) == 0, -0.1, -0.15),
    # Borrow cost: short sellers paying a lot to bet against it
    ("expensive_to_short", "Costs over 20% a year to borrow for shorting (Interactive Brokers)",
     lambda s: (_get(s, "borrow_fee") or 0) > 20, -0.15, -0.25),
    # Opening gaps
    ("gap_faded", "Opened more than 10% above the prior close, then sold off below the open",
     lambda s: (_get(s, "gap") or 0) > 0.10 and (_get(s, "after_open") or 0) < 0, -0.2, -0.2),
    ("gap_and_go", "Opened more than 10% higher and kept climbing more than 5% after the open",
     lambda s: (_get(s, "gap") or 0) > 0.10 and (_get(s, "after_open") or 0) > 0.05, 0.1, 0.0),
    # Options activity
    ("call_buying", "Call option volume above open interest and 3x put volume (fresh bullish bets)",
     lambda s: (_get(s, "opt_call_volume") or 0) >= 1000
     and (_get(s, "opt_call_volume") or 0) > (_get(s, "opt_call_oi") or 0)
     and (_get(s, "opt_call_volume") or 0) > 3 * (_get(s, "opt_put_volume") or 0), 0.15, 0.15),
    ("put_buying", "Put option volume above open interest and 2x call volume (fresh bearish bets)",
     lambda s: (_get(s, "opt_put_volume") or 0) >= 1000
     and (_get(s, "opt_put_volume") or 0) > (_get(s, "opt_put_oi") or 0)
     and (_get(s, "opt_put_volume") or 0) > 2 * (_get(s, "opt_call_volume") or 0), -0.15, -0.15),
    # Sector
    ("sector_tailwind", "Its sector fund is above its 20-day average and up more than 2% this week",
     lambda s: (_get(s, "sector_dist_ma20") or 0) > 0 and (_get(s, "sector_ret_5d") or 0) > 0.02, 0.1, 0.15),
    ("sector_headwind", "Its sector fund is below its 20-day average and down more than 2% this week",
     lambda s: (_get(s, "sector_dist_ma20") or 0) < 0 and (_get(s, "sector_ret_5d") or 0) < -0.02, -0.1, -0.15),
    ("crowd_bearish", "Most StockTwits posts tagged bearish",
     lambda s: (_get(s, "st_tagged") or 0) >= 10 and _ok(_get(s, "st_bull_ratio"))
     and _get(s, "st_bull_ratio") < 0.4, -0.1, -0.1),
]

# An earnings report before the call is checked can swing the price either way, so the call is
# pulled halfway back toward a coin flip.
EARNINGS_DAMPEN = 0.5


def earnings_ahead(s, horizon):
    n = _get(s, "earnings_next_days")
    return n is not None and 0 < n <= (1 if horizon == "1d" else 5)

SIGNAL_KEYS = ["close", "ret_1d", "ret_5d", "ret_20d", "dist_ma20", "rsi14", "volume_z",
               "filings_3d", "dilution_30d", "insider_net_30d", "reverse_split_60d",
               "mentions", "mentions_z", "mention_jump", "sentiment", "trends_z", "short_ratio",
               "short_ratio_z", "short_pct_float", "mkt_ret_5d", "mkt_dist_ma20", "vix",
               "vix_chg_5d", "earnings_next_days", "earnings_move", "earnings_surprise",
               "news_count", "news_tone", "float_shares", "st_tagged", "st_bull_ratio",
               "shelf_365d", "borrow_fee", "borrow_avail", "gap", "after_open", "opt_call_volume",
               "opt_put_volume", "opt_call_oi", "opt_put_oi", "sector_ret_5d", "sector_dist_ma20"]


def predict(s, horizon, weights=None):
    """weights: optional {rule: weight} learned from past calls (see learn.py); missing rules
    keep their starting weight."""
    col = 3 if horizon == "1d" else 4
    weights = weights or {}
    logit = BASE
    fired = []
    for rule in RULES:
        try:
            hit = bool(rule[2](s))
        except Exception:
            hit = False
        if hit:
            w = weights.get(rule[0], rule[col])
            logit += w
            fired.append({"rule": rule[0], "why": rule[1], "weight": w, "start_weight": rule[col]})
    ahead = earnings_ahead(s, horizon)
    if ahead:
        logit *= EARNINGS_DAMPEN
    p = 1 / (1 + math.exp(-logit))
    return {
        "earnings_ahead": int(ahead),
        "direction": "up" if p >= 0.5 else "down",
        "prob_up": round(p, 4),
        "confidence": round(abs(p - 0.5) * 2, 4),
        "reasons": fired,
        "pump_flag": int(is_pump(s)),
    }


def snapshot(s):
    out = {}
    for k in SIGNAL_KEYS:
        v = _get(s, k) if k in s else None
        out[k] = None if v is None else round(v, 5)
    return out
