"""Learn rule weights from the picker's own checked calls.

Every rule in model.RULES starts with a hand-set weight. Each morning, before new calls are
made, this module looks at every call that has been checked so far and asks, rule by rule:
when this rule fired, did the stock move the way the rule said it would? Rules that keep being
right gain weight; rules that keep being wrong lose it.

Guards against chasing noise (a few weeks of small-stock moves are mostly luck):
- Shrinkage: each rule is treated as if it already had PRIOR_CALLS days of results at the hit rate
  its starting weight implies, so a handful of results barely moves it.
- Gentle scale: it takes a rule doing SCALE (15) points better than expected, after shrinkage,
  to double its weight, and that much worse to switch it off.
- Bounds: a weight can fall to 0 (rule switched off) but never flip direction or grow past
  MAX_MULT times its starting weight.
- One vote per day: stocks called the same day tend to move together with the market, so all
  of a rule's calls from one day count as a single result (the share that were right).
- Recency: a result loses half its say after HALF_LIFE_DAYS, so the weights keep adapting.
- No look-ahead: only calls whose result was known by the day being predicted are used.

The weights used each day are saved in the append-only `weights` table, so the page can show
how they have shifted over time. The base rate (small caps drift down) is not learned: a few
weeks of market direction would just make the picker chase the market.
"""
import json
import math
from datetime import date, datetime, timezone

from . import model

PRIOR_CALLS = 60
HALF_LIFE_DAYS = 90
MAX_MULT = 2.0
SCALE = 0.15  # hit-rate points above (below) expected that double (zero) a weight


def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def starting_weights(horizon):
    col = 3 if horizon == "1d" else 4
    return {r[0]: r[col] for r in model.RULES}


def evidence(conn, as_of, horizon):
    """Per rule: raw and recency-weighted counts of calls where it fired, and how many were right.

    "Right" means the stock moved the way the rule leans (its starting weight's sign),
    whatever the overall call was.
    """
    start = starting_weights(horizon)
    ev = {r: {"n": 0, "right": 0, "wn": 0.0, "wright": 0.0} for r in start}
    rows = conn.execute(
        "SELECT p.as_of, p.reasons, o.actual_return, o.target_date FROM predictions p "
        "JOIN outcomes o ON o.prediction_id = p.id "
        "WHERE p.horizon = ? AND o.target_date <= ? AND p.as_of < ?", (horizon, as_of, as_of))
    today = date.fromisoformat(as_of)
    by_day = {}  # (rule, day called) -> [age weight, calls, right]
    for called, reasons, ret, target in rows:
        if not ret:
            continue  # unchanged price says nothing either way
        age = max(0, (today - date.fromisoformat(target)).days)
        for r in json.loads(reasons):
            name = r.get("rule")
            if name not in ev or start[name] == 0:
                continue
            right = (ret > 0) == (start[name] > 0)
            ev[name]["n"] += 1
            ev[name]["right"] += int(right)
            d = by_day.setdefault((name, called), [0.5 ** (age / HALF_LIFE_DAYS), 0, 0])
            d[1] += 1
            d[2] += int(right)
    # Stocks called on the same day mostly move with the market together, so each day counts as
    # one result per rule (its share right), not one per stock.
    for (name, _), (w, n, right) in by_day.items():
        ev[name]["wn"] += w
        ev[name]["wright"] += w * right / n
    return ev


def learned(start_w, wn, wright):
    """Shrunk weight for one rule from its recency-weighted record.

    The rule's starting weight implies a hit rate p0. Its observed hit rate is shrunk toward p0
    as if it already had PRIOR_CALLS days at p0; the gap that remains, in hit-rate points, scales
    the weight: SCALE points better than expected doubles it, SCALE points worse switches it off.
    Working in hit-rate points (not log-odds) keeps small-weight rules from swinging on a few
    results.
    """
    if start_w == 0:
        return 0.0
    p0 = _sigmoid(abs(start_w))
    gap = (wright - wn * p0) / (wn + PRIOR_CALLS)  # shrunk hit rate minus p0
    mult = min(max(1 + gap / SCALE, 0.0), MAX_MULT)
    return start_w * mult


def compute(conn, as_of, horizon):
    start = starting_weights(horizon)
    ev = evidence(conn, as_of, horizon)
    out = {}
    for name, w0 in start.items():
        e = ev[name]
        out[name] = {"start": w0, "weight": round(learned(w0, e["wn"], e["wright"]), 4),
                     "n": e["n"], "right": e["right"]}
    return out


def weights_for(conn, as_of, horizon):
    """The weights to use for calls made on as_of: saved ones if this day already has them,
    otherwise learn them now and save them (append-only)."""
    rows = conn.execute("SELECT rule, weight FROM weights WHERE as_of=? AND horizon=?",
                        (as_of, horizon)).fetchall()
    if rows:
        return {r[0]: r[1] for r in rows}
    w = compute(conn, as_of, horizon)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.executemany(
        "INSERT INTO weights (created_at, as_of, horizon, rule, start_weight, weight, n, n_right) "
        "VALUES (?,?,?,?,?,?,?,?)",
        [(now, as_of, horizon, k, v["start"], v["weight"], v["n"], v["right"]) for k, v in w.items()])
    conn.commit()
    return {k: v["weight"] for k, v in w.items()}


def summary(conn):
    """What the page shows: current weights, their history, and whether learning has helped."""
    out = {"prior_calls": PRIOR_CALLS, "half_life_days": HALF_LIFE_DAYS, "max_mult": MAX_MULT, "scale": SCALE,
           "horizons": {}}
    why = {r[0]: r[1] for r in model.RULES}
    for h in ("1d", "1w"):
        rows = conn.execute("SELECT as_of, rule, start_weight, weight, n, n_right FROM weights "
                            "WHERE horizon=? ORDER BY as_of", (h,)).fetchall()
        if not rows:
            out["horizons"][h] = None
            continue
        days = sorted({r[0] for r in rows})
        hist = {}
        for as_of, rule, w0, w, n, right in rows:
            hist.setdefault(rule, []).append({"date": as_of, "weight": w, "n": n, "right": right})
        latest = days[-1]
        rules = []
        for as_of, rule, w0, w, n, right in rows:
            if as_of != latest:
                continue
            rules.append({"rule": rule, "why": why.get(rule, rule), "start": w0, "weight": w,
                          "n": n, "right": right, "history": [x["weight"] for x in hist[rule]]})
        changes = []
        prev = {}
        for d in days:
            for x in [r for r in rows if r[0] == d]:
                rule, w = x[1], x[3]
                if rule in prev and abs(w - prev[rule]) >= 0.005:
                    changes.append({"date": d, "rule": rule, "from": prev[rule], "to": w,
                                    "start": x[2]})
                prev[rule] = w
        out["horizons"][h] = {"since": days[0], "latest": latest, "days": len(days),
                              "rules": rules, "changes": changes[-40:][::-1],
                              "learned_from": conn.execute(
                                  "SELECT COUNT(*) FROM predictions p JOIN outcomes o ON "
                                  "o.prediction_id=p.id WHERE p.horizon=? AND o.target_date<=?",
                                  (h, latest)).fetchone()[0],
                              "compare": compare(conn, h)}
    return out


def compare(conn, horizon):
    """On checked calls, how did the learned weights do vs the original (starting) weights?

    Both are scored on exactly the same calls: those made once learning was on. The original
    call is rebuilt from the rules that fired, which every call stores with the starting weight
    it had then (rules since removed keep theirs). Returns totals, a day-by-day running count
    for the page's chart, and the calls where the two disagreed.
    """
    start = starting_weights(horizon)
    n = changed = learned_right = start_right = 0
    days, flips = {}, []
    for as_of, ticker, direction, reasons, ret in conn.execute(
            "SELECT p.as_of, p.ticker, p.direction, p.reasons, o.actual_return FROM predictions p "
            "JOIN outcomes o ON o.prediction_id=p.id JOIN (SELECT DISTINCT as_of FROM weights "
            "WHERE horizon=?) w ON w.as_of = p.as_of WHERE p.horizon=? ORDER BY p.as_of, p.ticker",
            (horizon, horizon)):
        if not ret:
            continue
        logit = model.BASE + sum(r.get("start_weight", start.get(r["rule"], 0)) for r in json.loads(reasons))
        start_dir = "up" if logit >= 0 else "down"
        actual = "up" if ret > 0 else "down"
        n += 1
        learned_right += direction == actual
        start_right += start_dir == actual
        changed += direction != start_dir
        d = days.setdefault(as_of, {"date": as_of, "n": 0, "learned": 0, "original": 0})
        d["n"] += 1
        d["learned"] += direction == actual
        d["original"] += start_dir == actual
        if direction != start_dir:
            flips.append({"as_of": as_of, "ticker": ticker, "learned": direction,
                          "original": start_dir, "actual_return": ret})
    series, tn, tl, to = [], 0, 0, 0
    for d in days.values():
        tn, tl, to = tn + d["n"], tl + d["learned"], to + d["original"]
        series.append({**d, "learned_rate": tl / tn, "original_rate": to / tn})
    return {"n": n, "changed": changed, "learned_right": learned_right, "start_right": start_right,
            "series": series, "flips": flips[::-1]}
