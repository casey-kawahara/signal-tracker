"""Command line: python -m tracker <command>

  daily     collect data, score old predictions, lock new ones, rebuild the page
  collect   only pull data
  predict   only lock new predictions
  resolve   only score predictions whose horizon has passed
  backtest  replay the rules over past data
  report    rebuild docs/index.html
  verify    check that no locked prediction was changed
  chatter-backtest  load chatter history and test the chatter-only rules on the latest year
  fit       fit rule weights on older history and test them on the latest year
  mistakes-fit  find what past wrong calls have in common and test the second look (mistakes.py)
  bigmove-fit  fit the odds of a 15%+ jump or drop (bigmove.py) and check them on the latest year
"""
import argparse
import logging
import sys
from datetime import date

from . import backtest, bigmove, chatter, config, db, fit, mistakes, predict, report, scanner
from .sources import borrow, earnings, finra, news, options, prices, reddit, sec, stocktwits, trends

log = logging.getLogger("tracker")


def _step(conn, name, fn, *a):
    try:
        out = fn(*a)
        if isinstance(out, tuple) and len(out) == 2:
            good, bad = out
            status = "ok" if bad == 0 else ("partial" if good else "error")
            db.log_run(conn, name, status, f"{good} ok, {bad} failed (see Actions log)" if bad
                       else f"{good} ok")
        elif out == "skipped":
            db.log_run(conn, name, "skipped", "not set up")
        elif isinstance(out, list):
            db.log_run(conn, name, "ok" if out else "error", f"{len(out)} found")
        else:
            db.log_run(conn, name, "ok", "" if out is None else out)
        return out
    except Exception as e:  # one bad source should not stop the rest
        log.exception("%s failed", name)
        db.log_run(conn, name, "error", repr(e))
        return None


def pending_tickers(conn):
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT p.ticker FROM predictions p LEFT JOIN outcomes o "
        "ON o.prediction_id = p.id WHERE o.prediction_id IS NULL")]


def has_history(conn, as_of):
    def check(t):
        r = conn.execute("SELECT COUNT(*), MAX(date) FROM prices WHERE ticker=?", (t,)).fetchone()
        return r[0] >= config.MIN_HISTORY_DAYS and r[1] == as_of
    return check


def collect(conn):
    """Pull data, then pick and lock today's stocks. Returns today's picks."""
    # 1. Market (S&P 500, small caps, VIX) + stocks still waiting to be scored
    _step(conn, "prices", prices.fetch, conn, config.CONTEXT_TICKERS + pending_tickers(conn))
    as_of = conn.execute("SELECT MAX(date) FROM prices WHERE ticker=?",
                         (config.MARKET_TICKER,)).fetchone()[0]
    if not as_of:
        log.error("no market data; stopping")
        return []
    # 2. Scan for the stocks getting the most unusual attention
    ranked = _step(conn, "scan", scanner.scan, conn, as_of) or []
    shortlist = [c["ticker"] for c in ranked[:config.PICKS_PER_DAY * 2]]
    _step(conn, "prices_shortlist", prices.fetch, conn,
          [t for t in shortlist + config.WATCHLIST if t not in pending_tickers(conn)])
    # 3. Lock today's picks before predicting anything
    picks = _step(conn, "pick", scanner.lock_picks, conn, as_of, ranked,
                  has_history(conn, as_of)) or []
    # 4. Extra signals for today's picks
    _step(conn, "sec", sec.fetch, conn, picks)
    _step(conn, "reddit_tone", reddit.fetch, conn, picks, as_of)
    _step(conn, "finra_short_volume", finra.fetch, conn, picks)
    _step(conn, "short_interest_float", prices.short_interest, conn, picks, as_of)
    _step(conn, "google_trends", trends.fetch, conn, picks)
    _step(conn, "earnings_dates", earnings.fetch, conn, picks)
    _step(conn, "news", news.fetch, conn, picks)
    _step(conn, "stocktwits", stocktwits.fetch, conn, picks, as_of)
    _step(conn, "borrow_cost", borrow.fetch, conn, picks, as_of)
    _step(conn, "options", options.fetch, conn, picks, as_of)
    return picks


def todays_picks(conn):
    as_of = conn.execute("SELECT MAX(as_of) FROM selections").fetchone()[0]
    return [r[0] for r in conn.execute("SELECT ticker FROM selections WHERE as_of=? ORDER BY rank",
                                       (as_of,))]


def _recent_picks(conn, days=60):
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT ticker FROM selections WHERE as_of >= date('now', ?)", (f"-{days} days",))]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tracker", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["daily", "collect", "predict", "resolve", "backtest",
                                        "report", "verify", "fit", "bigmove-fit",
                                        "mistakes-fit",
                                        "chatter-backtest"])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    conn = db.connect()
    cmd = args.command
    if cmd in ("daily", "collect"):
        collect(conn)
    if cmd in ("daily", "resolve"):
        _step(conn, "resolve", predict.resolve, conn)
        _step(conn, "chatter_history", chatter.import_history, conn)
        _step(conn, "chatter_resolve", chatter.resolve, conn)
    if cmd == "daily":
        _step(conn, "learn_from_misses", mistakes.refresh, conn)
    if cmd in ("daily", "predict"):
        _step(conn, "predict", predict.make_predictions, conn, todays_picks(conn) or None)
        _step(conn, "chatter_predict", chatter.make_predictions, conn, todays_picks(conn))
    if cmd in ("backtest", "daily"):  # takes seconds, so refresh it every run
        s = backtest.run(conn, sorted(set(todays_picks(conn)) | set(_recent_picks(conn))) or None)
        if s:
            for h, v in s["horizons"].items():
                log.info("backtest %s: hit %.1f%% vs always-up %.1f%% (n=%d)", h,
                         v["hit_rate"] * 100, v["always_up"] * 100, v["n"])
    if cmd == "fit":
        r = fit.run(conn)
        if not r:
            print("Not enough history to fit")
            return 1
        print(f"Trained {r['train'][0]}..{r['train'][1]}, tested {r['test'][0]}..{r['test'][1]}, "
              f"{r['stocks']} stocks")
        for h, v in r["horizons"].items():
            print(f"{h}: hand-set {v['start']['hit_rate']:.1%}  fitted {v['fitted']['hit_rate']:.1%}  "
                  f"always-down {v['always_down']:.1%}  always-up {v['always_up']:.1%}  "
                  f"-> {'switch' if v['adopt'] else 'keep hand-set'}")
        return 0
    if cmd == "mistakes-fit":
        r = mistakes.run(conn)
        if not r:
            print("Not enough history to fit")
            return 1
        for h, v in r["horizons"].items():
            print(f"{h}: up calls {'on' if v['on']['up'] else 'off'}, down calls {'on' if v['on']['down'] else 'off'}")
            for s in v["test"]["halves"]:
                k, x = s["up_kept"], s["up_cancelled"]
                print(f"  {s['from']}..{s['to']}: right {s['rules']:.1%} -> {s['checked']:.1%} (always down "
                      f"{s['always_down']:.1%}); up calls kept {k['n']}, rose {k['rose'] or 0:.1%}; "
                      f"cancelled {x['n']}, rose {x['rose'] or 0:.1%}")
            for d, p in v["patterns"].items():
                print(f"  {d} calls, usually wrong {p['usual'] or 0:.1%}: " + "; ".join(
                    f"{c['why']} {c['wrong']:.1%}" for c in p["checks"][:5]))
        return 0
    if cmd == "bigmove-fit":
        r = bigmove.run(conn)
        if not r:
            print("Not enough history to fit")
            return 1
        print(f"Trained {r['train'][0]}..{r['train'][1]}, tested {r['test'][0]}..{r['test'][1]}, "
              f"{r['stocks']} stocks")
        for t, v in r["test_check"].items():
            print(f"{t}: usual {v['base_rate']:.1%}, AUC {v['auc']}  " + "  ".join(
                f"said {b['predicted']:.0%} -> {b['actual']:.0%} (n={b['n']})" for b in v["buckets"]))
        return 0
    if cmd == "chatter-backtest":
        print(f"imported {chatter.import_history(conn)} history rows")
        r = chatter.backtest(conn)
        if not r:
            print("Not enough history")
            return 1
        print(f"Trained {r['train'][0]}..{r['train'][1]}, tested {r['test'][0]}..{r['test'][1]}, "
              f"{r['stocks']} stocks")
        for h, v in r["horizons"].items():
            print(f"{h}: chatter {v['fitted']['hit_rate']:.1%} (hand-set {v['start']['hit_rate']:.1%})  "
                  f"always-down {v['always_down']:.1%}  buy calls {v['fitted']['buy_calls']} "
                  f"right {v['fitted']['buy_hit_rate'] or 0:.1%}  weights {v['weights']}")
            for r_ in v["rules"]:
                print("   ", r_)
            for b in v["buckets"]:
                print("   ", b)
        return 0
    if cmd == "verify":
        ok, n = db.verify_chain(conn)
        ok2, n2 = db.verify_chain(conn, "chatter_predictions")
        print(f"{'OK' if ok else 'BROKEN'}: {n} predictions verified")
        print(f"{'OK' if ok2 else 'BROKEN'}: {n2} chatter-only predictions verified")
        return 0 if ok and ok2 else 1
    if cmd in ("daily", "report", "backtest", "predict", "resolve"):
        path = report.write(conn)
        log.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
