import json
import os
import sqlite3
from datetime import date, timedelta

os.environ["TRACKER_OFFLINE"] = "1"

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from tracker import config, db, model, predict, signals  # noqa: E402
from tracker.sources import reddit, synthetic  # noqa: E402


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    synthetic.prices(c, ["AAA", config.MARKET_TICKER], n=200)
    synthetic.filings(c, ["AAA"])
    return c


def _lock_one(conn):
    last = conn.execute("SELECT MAX(date) FROM prices").fetchone()[0]
    return predict.make_predictions(conn, ["AAA"], today=date.fromisoformat(last) + timedelta(1))


def test_predictions_cannot_be_edited_or_deleted(conn):
    assert _lock_one(conn) == 2
    with pytest.raises(sqlite3.DatabaseError, match="locked"):
        conn.execute("UPDATE predictions SET direction='up'")
    with pytest.raises(sqlite3.DatabaseError, match="locked"):
        conn.execute("DELETE FROM predictions")


def test_same_day_is_not_predicted_twice(conn):
    assert _lock_one(conn) == 2
    assert _lock_one(conn) == 0


def test_hash_chain_detects_tampering(conn):
    _lock_one(conn)
    assert db.verify_chain(conn) == (True, 2)
    conn.execute("DROP TRIGGER predictions_no_update")
    conn.execute("UPDATE predictions SET direction = CASE direction WHEN 'up' THEN 'down' "
                 "ELSE 'up' END WHERE id = 1")
    assert db.verify_chain(conn)[0] is False


def test_resolve_scores_against_later_close(conn):
    _lock_one(conn)
    p = conn.execute("SELECT * FROM predictions WHERE horizon='1d'").fetchone()
    assert predict.resolve(conn) == 0  # no future bar yet
    nxt = (date.fromisoformat(p["as_of"]) + timedelta(days=3)).isoformat()
    for t in ("AAA", config.MARKET_TICKER):
        conn.execute("INSERT INTO prices VALUES (?,?,?,?,?,?,?)", (t, nxt, 1, 1, 1,
                     p["base_close"] * 1.1 if t == "AAA" else 500, 1e6))
    assert predict.resolve(conn) == 1
    o = conn.execute("SELECT * FROM outcomes").fetchone()
    assert o["actual_return"] == pytest.approx(0.1)
    assert o["correct"] == (1 if p["direction"] == "up" else 0)


def test_signals_do_not_peek_ahead(conn):
    full = signals.build(conn, "AAA")
    cut = full.index[150].strftime("%Y-%m-%d")
    conn.execute("DELETE FROM prices WHERE ticker='AAA' AND date > ?", (cut,))
    part = signals.build(conn, "AAA")
    cols = ["ret_1d", "ret_5d", "dist_ma20", "rsi14", "volume_z", "dilution_30d"]
    pd.testing.assert_series_equal(full.loc[cut, cols], part.loc[cut, cols], check_names=False)


def test_pump_rule():
    s = {"mentions_z": 3.0, "ret_1d": 0.25, "filings_3d": 0, "volume_z": 1}
    assert model.is_pump(s)
    assert not model.is_pump({**s, "filings_3d": 1})  # news explains it
    p = model.predict(s, "1w")
    assert p["direction"] == "down" and p["pump_flag"] == 1


def test_missing_signals_are_neutral():
    p = model.predict({"close": 1.0}, "1d")
    assert p["reasons"] == [] and 0.45 < p["prob_up"] < 0.5


def test_sentiment():
    assert reddit.sentiment("to the moon 🚀 buying calls") > 0
    assert reddit.sentiment("another dilution offering, total scam") < 0


def test_demo_end_to_end(tmp_path):
    import scripts.demo as demo
    out = demo.simulate(days=12, out_dir=tmp_path)
    html = out.read_text()
    assert "Stock Signals" in html and "/*__DATA__*/null" not in html


def test_scanner_score_and_reasons():
    from tracker import scanner
    quiet = {"vol_ratio": 1.0, "mentions": 2, "mentions_prev": 2, "change": 0.01}
    hot = {"vol_ratio": 6.0, "mentions": 80, "mentions_prev": 5, "change": 0.25}
    assert scanner.score(hot) > scanner.score(quiet)
    why = scanner.reasons(hot)
    assert any("trading volume" in w for w in why) and any("Reddit" in w for w in why)
    assert scanner.reasons(quiet) == ["One of the most actively traded small stocks yesterday"]


def test_picks_are_locked_and_fill_from_backup(conn, monkeypatch):
    from tracker import scanner
    monkeypatch.setattr(config, "WATCHLIST", ["AAA"])
    last = conn.execute("SELECT MAX(date) FROM prices").fetchone()[0]
    ranked = [{"ticker": "NOPE", "score": 9.0, "vol_ratio": 5}]  # no price history -> skipped
    picks = scanner.lock_picks(conn, last, ranked, lambda t: t == "AAA", n=2)
    assert picks == ["AAA"]
    row = conn.execute("SELECT reasons FROM selections").fetchone()
    assert "backup" in row[0]
    # same day again returns the locked picks, even with a different scan
    assert scanner.lock_picks(conn, last, [{"ticker": "AAA", "score": 1}], lambda t: True) == ["AAA"]
    with pytest.raises(sqlite3.DatabaseError, match="locked"):
        conn.execute("DELETE FROM selections")


def test_spac_shells_are_skipped():
    from tracker import scanner
    base = {"price": 10.0, "market_cap": 3e8, "volume": 5e6, "avg_volume": 1e5}
    assert not scanner.eligible({**base, "name": "TRG Latin America Acquisitions"})
    assert scanner.eligible({**base, "name": "Brand Engagement Network Inc."})


# ---------- learning from past calls ----------
from tracker import learn  # noqa: E402


def _fake_call(conn, as_of, target, ret, rules, horizon="1d"):
    """Insert a checked call where the given rules fired (bypasses the hash chain on purpose)."""
    reasons = json.dumps([{"rule": r, "weight": 0} for r in rules])
    cur = conn.execute(
        "INSERT INTO predictions (created_at, as_of, ticker, horizon, direction, prob_up, "
        "confidence, base_close, signals, reasons, pump_flag, prev_hash, hash) "
        "VALUES ('x',?,?,?,'down',0.4,0.2,1,'{}',?,0,'x','x')",
        (as_of, f"T{conn.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]}", horizon, reasons))
    conn.execute("INSERT INTO outcomes VALUES (?,?,?,?,?,?,?)",
                 (cur.lastrowid, "x", target, 1 + ret, ret, 0.0, int(ret < 0)))


def test_no_history_keeps_starting_weights(tmp_path):
    c = db.connect(tmp_path / "w.db")
    w = learn.weights_for(c, "2026-12-01", "1d")
    assert w == pytest.approx(learn.starting_weights("1d"))


def test_rule_that_keeps_being_right_gains_weight_and_wrong_loses(tmp_path):
    c = db.connect(tmp_path / "w.db")
    for i in range(150):  # pump_pattern leans down and was right; oversold leans up and was wrong
        d = (date(2026, 6, 1) + timedelta(i)).isoformat()
        _fake_call(c, d, d, -0.05, ["pump_pattern", "oversold"])
    w = learn.weights_for(c, "2026-11-03", "1d")
    s = learn.starting_weights("1d")
    assert w["pump_pattern"] < s["pump_pattern"] < 0       # stronger "down"
    assert w["pump_pattern"] >= learn.MAX_MULT * s["pump_pattern"]  # but capped
    assert 0 <= w["oversold"] < s["oversold"]                # weaker, never flipped
    assert w["dilution"] == s["dilution"]                   # never fired: unchanged


def test_few_results_barely_move_weights(tmp_path):
    c = db.connect(tmp_path / "w.db")
    for i in range(4):  # 4 misses on different days
        _fake_call(c, f"2026-11-0{i + 1}", f"2026-11-0{i + 2}", 0.05, ["pump_pattern"])
    w = learn.weights_for(c, "2026-11-03", "1d")["pump_pattern"]
    assert w < 0 and abs(w) > 0.75 * 0.5


def test_no_look_ahead_and_weights_are_locked(tmp_path):
    c = db.connect(tmp_path / "w.db")
    for i in range(40):
        _fake_call(c, "2026-11-01", "2026-11-10", -0.05, ["oversold"])  # result known Nov 10
    assert learn.weights_for(c, "2026-11-05", "1d")["oversold"] == pytest.approx(0.2)
    assert learn.weights_for(c, "2026-11-11", "1d")["oversold"] < 0.2


def test_one_market_day_counts_once(tmp_path):
    c = db.connect(tmp_path / "w.db")
    for i in range(30):  # 30 stocks, all called the same day, all wrong
        _fake_call(c, "2026-11-01", "2026-11-02", 0.05, ["pump_pattern"])
    w = learn.weights_for(c, "2026-11-03", "1d")["pump_pattern"]
    assert -0.5 < w < -0.4
    with pytest.raises(sqlite3.DatabaseError, match="locked"):
        c.execute("UPDATE weights SET weight = 1")


def test_predictions_use_and_record_learned_weights(conn):
    _lock_one(conn)
    as_of = conn.execute("SELECT as_of FROM predictions").fetchone()[0]
    assert conn.execute("SELECT COUNT(*) FROM weights WHERE as_of=?", (as_of,)).fetchone()[0] \
        == 2 * len(model.RULES)
    from tracker import report
    s = report.build(conn)["learning"]["horizons"]["1d"]
    assert s["latest"] == as_of and len(s["rules"]) == len(model.RULES)


def test_market_mood_signals_come_from_iwm_and_vix(conn):
    synthetic.prices(conn, ["IWM", "^VIX"], n=200)
    f = signals.build(conn, "AAA")
    last = f.iloc[-1]
    iwm = pd.read_sql_query("SELECT close FROM prices WHERE ticker='IWM' ORDER BY date", conn)["close"]
    assert last["mkt_ret_5d"] == pytest.approx(iwm.iloc[-1] / iwm.iloc[-6] - 1)
    assert last["vix"] > 0
    # The market-mood rules were dropped (they fitted to ~0); the facts still feed the details.
    s = dict(last)
    s.update(mkt_dist_ma20=0.02, mkt_ret_5d=0.03, vix_chg_5d=0.4)
    rules = {r["rule"] for r in model.predict(s, "1d")["reasons"]}
    assert not rules & {"market_tailwind", "market_headwind", "fear_spike"}


def test_earnings_signals_use_the_reaction_day(conn):
    days = [r[0] for r in conn.execute("SELECT date FROM prices WHERE ticker='AAA' ORDER BY date")]
    reacted, upcoming = days[-2], (date.fromisoformat(days[-1]) + timedelta(days=1))
    while upcoming.weekday() >= 5:
        upcoming += timedelta(days=1)
    for d in (reacted, upcoming.isoformat()):
        conn.execute("INSERT INTO earnings VALUES ('AAA',?,?,0.1,NULL,NULL,'')", (d, d))
    f = signals.build(conn, "AAA")
    c = f["close"]
    assert f["earnings_move"].iloc[-1] == pytest.approx(c.iloc[-2] / c.iloc[-3] - 1)
    assert f["earnings_next_days"].iloc[-1] == 1
    assert pd.isna(f["earnings_move"].iloc[-5])  # older than 3 sessions before the report


def test_earnings_ahead_pulls_the_call_toward_a_coin_flip():
    s = {"ret_5d": 0.5, "earnings_next_days": 1}
    near, far = model.predict(s, "1d"), model.predict({"ret_5d": 0.5}, "1d")
    assert near["earnings_ahead"] == 1 and far["earnings_ahead"] == 0
    assert near["confidence"] < far["confidence"]
    assert model.predict({"ret_5d": 0.5, "earnings_next_days": 4}, "1w")["earnings_ahead"] == 1
    assert model.predict({"ret_5d": 0.5, "earnings_next_days": 4}, "1d")["earnings_ahead"] == 0


def test_earnings_react_date_handles_after_close_reports():
    from tracker.sources import earnings
    fri_pm = pd.Timestamp("2026-12-04 16:00", tz="America/New_York")
    mon_am = pd.Timestamp("2026-12-07 08:00", tz="America/New_York")
    assert earnings.react_date(fri_pm).isoformat() == "2026-12-07"
    assert earnings.react_date(mon_am).isoformat() == "2026-12-07"


def test_news_counts_headlines_since_the_last_session(conn):
    from tracker.sources import news
    days = [r[0] for r in conn.execute("SELECT date FROM prices WHERE ticker='AAA' ORDER BY date")]
    rows = [(days[-3] + "T15:00:00+00:00", "AAA receives FDA approval"),       # 2 sessions back
            (days[-2] + "T23:30:00+00:00", "AAA announces public offering"),   # evening before last
            (days[-1] + "T23:30:00+00:00", "AAA wins record contract")]        # after the last close
    for when, title in rows:
        conn.execute("INSERT INTO news VALUES ('AAA',?,?,'Wire',?,?)", (when, title, title, news.tone(title)))
    f = signals.build(conn, "AAA")
    assert f["news_count"].iloc[-1] == 1 and f["news_tone"].iloc[-1] > 0
    assert f["news_count"].iloc[-2] == 1 and f["news_tone"].iloc[-2] < 0
    assert pd.isna(f["news_count"].iloc[-10])  # before collection started: unknown, not zero


def test_a_headline_stops_the_pump_rule():
    s = {"volume_z": 4, "ret_1d": 0.2, "filings_3d": 0}
    assert model.is_pump(s)
    assert not model.is_pump({**s, "news_count": 2})
    rules = [r["rule"] for r in model.predict({**s, "news_count": 1, "news_tone": 0.5}, "1d")["reasons"]]
    assert "news_backed_move" in rules and "good_news" in rules and "pump_pattern" not in rules


def test_squeeze_and_crowd_rules():
    s = {"short_pct_float": 0.3, "float_shares": 10e6, "volume_z": 2, "ret_1d": 0.05}
    assert "squeeze_setup" in [r["rule"] for r in model.predict(s, "1d")["reasons"]]
    assert "squeeze_setup" not in [r["rule"] for r in model.predict({**s, "float_shares": 200e6}, "1d")["reasons"]]
    hype = {"st_tagged": 20, "st_bull_ratio": 0.95, "ret_5d": 0.4}
    assert "crowd_euphoric" in [r["rule"] for r in model.predict(hype, "1d")["reasons"]]


def test_stocktwits_summary_counts_the_past_day_only():
    from datetime import datetime, timezone
    from tracker.sources import stocktwits
    now = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    msgs = [{"created_at": "2026-12-08T10:00:00Z", "entities": {"sentiment": {"basic": "Bullish"}}},
            {"created_at": "2026-12-08T09:00:00Z", "entities": {"sentiment": None}},
            {"created_at": "2026-12-07T15:00:00Z", "entities": {"sentiment": {"basic": "Bearish"}}},
            {"created_at": "2026-12-05T15:00:00Z", "entities": {"sentiment": {"basic": "Bearish"}}}]
    assert stocktwits.summarize(msgs, now) == (3, 1, 1)


def test_news_parses_both_yfinance_shapes():
    from tracker.sources import news
    new = {"content": {"title": "X beats", "pubDate": "2026-12-07T21:00:00Z",
                       "provider": {"displayName": "Wire"}, "canonicalUrl": {"url": "u1"}}}
    old = {"title": "X misses", "providerPublishTime": 1765141200, "publisher": "Wire", "link": "u2"}
    assert news._parse(new)[1:] == ("X beats", "Wire", "u1")
    assert news._parse(old)[1:] == ("X misses", "Wire", "u2")


def test_borrow_file_parsing():
    from tracker.sources import borrow
    text = ("#BOF|2026.12.08|20:45:02\n"
            "#SYM|CUR|NAME|CON|ISIN|REBATERATE|FEERATE|AVAILABLE|\n"
            "AAA|USD|AAA CORP|123|US0000000001|-24.1|28.4512|15000|\n"
            "BBB|USD|BBB INC|456|US0000000002|3.9|0.25|>10000000|\n"
            "#EOF|2\n")
    t = borrow.parse(text)
    assert t["AAA"] == (28.4512, 15000.0) and t["BBB"] == (0.25, 10000000.0)
    assert "expensive_to_short" in [r["rule"] for r in model.predict({"borrow_fee": 28.4}, "1d")["reasons"]]


def test_gap_signals_and_rules(conn):
    days = [r[0] for r in conn.execute("SELECT date FROM prices WHERE ticker='AAA' ORDER BY date")]
    prev = conn.execute("SELECT close FROM prices WHERE ticker='AAA' AND date=?", (days[-2],)).fetchone()[0]
    conn.execute("UPDATE prices SET open=?, close=? WHERE ticker='AAA' AND date=?", (prev * 1.2, prev * 1.1, days[-1]))
    f = signals.build(conn, "AAA")
    assert f["gap"].iloc[-1] == pytest.approx(0.2)
    assert f["after_open"].iloc[-1] == pytest.approx(1.1 / 1.2 - 1)
    assert "gap_faded" in [r["rule"] for r in model.predict(f.iloc[-1], "1d")["reasons"]]


def test_sector_fund_signals(conn):
    synthetic.prices(conn, ["XBI"], n=200)
    conn.execute("INSERT INTO ticker_info VALUES ('AAA','Healthcare','Biotechnology','')")
    assert signals.sector_fund(conn, "AAA") == "XBI"
    f = signals.build(conn, "AAA")
    xbi = pd.read_sql_query("SELECT close FROM prices WHERE ticker='XBI' ORDER BY date", conn)["close"]
    assert f["sector_ret_5d"].iloc[-1] == pytest.approx(xbi.iloc[-1] / xbi.iloc[-6] - 1)


def test_options_rules():
    calls = {"opt_call_volume": 5000, "opt_call_oi": 3000, "opt_put_volume": 800, "opt_put_oi": 4000}
    assert "call_buying" in [r["rule"] for r in model.predict(calls, "1d")["reasons"]]
    puts = {"opt_call_volume": 500, "opt_call_oi": 3000, "opt_put_volume": 4000, "opt_put_oi": 2000}
    assert "put_buying" in [r["rule"] for r in model.predict(puts, "1d")["reasons"]]
    assert not model.predict({"opt_call_volume": 900, "opt_call_oi": 10}, "1d")["reasons"]


def test_fit_keeps_rule_direction_and_never_fires_stay_put():
    import numpy as np
    from tracker import fit
    rng = np.random.default_rng(0)
    X = (rng.random((4000, 3)) < 0.3).astype(float)
    X[:, 2] = 0  # never fires
    # rule 0 really pushes up, rule 1 (hand-set as a down rule) really pushes up too
    z = -0.1 + 0.8 * X[:, 0] + 0.8 * X[:, 1]
    y = (rng.random(4000) < 1 / (1 + np.exp(-z))).astype(float)
    w0 = np.array([0.2, -0.3, 0.15])
    w, b = fit.fit_weights(X, y, np.ones(4000), w0, -0.05, 0.0003)
    assert w[0] > 0.5          # learned it is stronger than guessed
    assert w[1] == 0.0         # a down rule may switch off but never flip to up
    assert w[2] == 0.15        # no evidence, keeps its guess


def test_fit_run_on_synthetic_history(tmp_path):
    from tracker import fit
    c = db.connect(tmp_path / "f.db")
    synthetic.prices(c, ["AAA", "BBB", "CCC", config.MARKET_TICKER], n=700)
    old = fit.PATH
    fit.PATH = tmp_path / "fit.json"
    try:
        r = fit.run(c, ["AAA", "BBB", "CCC"])
    finally:
        fit.PATH = old
    assert r and set(r["horizons"]) == {"1d", "1w"}
    assert r["train"][1] < r["test"][0]
    for v in r["horizons"].values():
        assert 0 <= v["fitted"]["hit_rate"] <= 1 and isinstance(v["adopt"], bool)


def test_chatter_picker_uses_no_prices_and_keeps_its_own_locked_log(conn):
    from tracker import chatter
    synthetic.trends(conn, ["AAA"])
    f = chatter.features(conn, "AAA")
    assert not {"close", "ret_1d", "volume_z"} & set(f.columns)
    last = conn.execute("SELECT MAX(date) FROM prices").fetchone()[0]
    made = chatter.make_predictions(conn, ["AAA"], today=date.fromisoformat(last) + timedelta(1))
    assert made == 2
    assert conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0  # main log untouched
    with pytest.raises(sqlite3.DatabaseError, match="locked"):
        conn.execute("UPDATE chatter_predictions SET direction='up'")
    assert db.verify_chain(conn, "chatter_predictions") == (True, 2)


def test_chatter_spike_rules():
    from tracker import chatter
    up = chatter.predict_one({"trends_z": -1.5, "st_tagged": 20, "st_bull_ratio": 0.3}, "1d",
                             chatter.start_weights("1d"))
    down = chatter.predict_one({"trends_z": 3.0, "buzz_jump": 5, "buzz_mentions": 40}, "1d",
                               chatter.start_weights("1d"))
    assert up["direction"] == "up" and down["direction"] == "down"
    assert {r["rule"] for r in down["reasons"]} == {"search_spike", "reddit_spike"}


def test_search_week_is_only_used_after_it_ends(tmp_path):
    from tracker import chatter
    c = db.connect(tmp_path / "s.db")
    synthetic.prices(c, [config.MARKET_TICKER], n=200)
    weeks = pd.date_range(end=pd.Timestamp(date.today()), periods=30, freq="W-SUN")
    c.executemany("INSERT INTO trends_weekly VALUES (?,?,?)",
                  [("AAA", w.strftime("%Y-%m-%d"), 50 + (i % 3)) for i, w in enumerate(weeks)])
    spike = weeks[-3]
    c.execute("UPDATE trends_weekly SET interest=100 WHERE date=?", (spike.strftime("%Y-%m-%d"),))
    f = chatter.features(c, "AAA")["trends_z"].dropna()
    assert (f[f.index <= spike + pd.Timedelta(days=6)] < 2).all()  # not known during its own week
    assert (f[f.index >= spike + pd.Timedelta(days=7)].iloc[:3] > 2).all()



def test_learned_vs_original_on_the_same_calls(tmp_path):
    c = db.connect(tmp_path / "w.db")
    _fake_call(c, "2026-12-01", "2026-12-02", -0.05, ["oversold"])  # before learning: ignored
    learn.weights_for(c, "2026-12-09", "1d")
    learn.weights_for(c, "2026-12-10", "1d")
    _fake_call(c, "2026-12-09", "2026-12-10", -0.05, [])           # both say down: right
    # learned call says down, but the original weights (oversold +0.2) would have said up
    reasons = json.dumps([{"rule": "oversold", "weight": 0.01, "start_weight": 0.2}])
    cur = c.execute("INSERT INTO predictions (created_at, as_of, ticker, horizon, direction, prob_up, "
                    "confidence, base_close, signals, reasons, pump_flag, prev_hash, hash) VALUES "
                    "('x','2026-12-10','ZZZ','1d','down',0.49,0.02,1,'{}',?,0,'x','x')", (reasons,))
    c.execute("INSERT INTO outcomes VALUES (?,?,?,?,?,?,?)", (cur.lastrowid, "x", "2026-12-11", 1.05, 0.05, 0.0, 0))
    r = learn.compare(c, "1d")
    assert (r["n"], r["learned_right"], r["start_right"], r["changed"]) == (2, 1, 2, 1)
    assert [(d["date"], d["learned_rate"], d["original_rate"]) for d in r["series"]] == \
        [("2026-12-09", 1.0, 1.0), ("2026-12-10", 0.5, 1.0)]
    assert r["flips"][0]["ticker"] == "ZZZ" and r["flips"][0]["original"] == "up"


def test_big_move_odds_fit_and_get_locked_with_the_call(conn, tmp_path, monkeypatch):
    from tracker import bigmove
    synthetic.prices(conn, ["BBB", "CCC"], n=420)
    monkeypatch.setattr(bigmove, "PATH", tmp_path / "bigmove.json")
    monkeypatch.setattr(bigmove, "TEST_DAYS", 100)
    r = bigmove.run(conn)
    assert r and set(r["weights"]) == set(bigmove.TARGETS)
    assert len(r["weights"]["jump_1d"]["w"]) == len(bigmove.FEATURES)
    _, s = signals.latest(conn, "AAA")
    o = bigmove.odds(s)
    assert set(o) == set(bigmove.TARGETS) and all(0 < v < 1 for v in o.values())
    _lock_one(conn)
    snap = json.loads(conn.execute("SELECT signals FROM predictions LIMIT 1").fetchone()[0])
    assert snap["jump_1d"] == o["jump_1d"]  # the odds are locked with the call
    assert bigmove.live_check(conn)["1d"]["n"] == 0  # nothing checked yet


def test_big_move_features_flag_cheap_runners():
    from tracker import bigmove
    names = [f[0] for f in bigmove.FEATURES]
    x = dict(zip(names, bigmove.features({"close": 1.5, "ret_1d": 0.3, "close_in_range": 0.9})))
    assert x["cheap_runner"] == 1 and x["strong_close"] == 1 and x["faded"] == 0
    x = dict(zip(names, bigmove.features({})))  # missing data stays neutral
    assert x["cheap_runner"] == 0 and x["move"] == 0


def test_logo_cleanup_rejects_blanks_and_flags_white_logos():
    import io
    from PIL import Image
    from tracker import logos

    def png(color, size=(200, 200), draw=None):
        im = Image.new("RGBA", size, color)
        if draw:
            im.paste(draw[0], draw[1])
        b = io.BytesIO()
        im.save(b, "PNG")
        return b.getvalue()

    assert logos._clean(b"not an image") is None
    assert logos._clean(png((0, 0, 0, 0))) is None            # fully transparent
    assert logos._clean(png((255, 255, 255, 255))) is None    # plain white square
    data, light = logos._clean(png((0, 0, 0, 0), draw=((20, 60, 200, 255), (40, 40, 160, 160))))
    assert not light and Image.open(io.BytesIO(data)).size == (120, 120)  # cropped to the logo
    _, light = logos._clean(png((0, 0, 0, 0), draw=((255, 255, 255, 255), (40, 40, 160, 160))))
    assert light                                               # white logo: page puts it on a dark tile


# ---------- learning from what wrong calls have in common ----------
def _miss_data(n_days=700, per_day=12, seed=0):
    """Fake replayed calls: up calls on stocks that jumped 10%+ usually fail, other up calls usually work."""
    import numpy as np
    import pandas as pd
    from tracker import mistakes as mk
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    df = pd.DataFrame({f"c:{c}": np.zeros(n) for c in mk.NAMES})
    df["date"] = np.repeat(pd.bdate_range("2024-01-01", periods=n_days).to_numpy(), per_day)
    df["ticker"] = np.tile([f"T{i}" for i in range(per_day)], n_days)
    df["c:day_up_10"] = (rng.random(n) < 0.4).astype(float)
    up = rng.random(n) < 0.5
    p_rise = np.where(up, np.where(df["c:day_up_10"] == 1, 0.35, 0.60), 0.45)
    for h in config.HORIZONS:
        df[f"p:{h}"] = np.where(up, 0.53, 0.45)
        df[f"ret:{h}"] = np.where(rng.random(n) < p_rise, 0.05, -0.05)
    return df


def _miss_fit(monkeypatch, df):
    from tracker import mistakes as mk
    monkeypatch.setattr(mk, "dataset", lambda conn, tickers: df)
    return mk.run(None, ["T"], save=False)


def _call(direction, prob):
    return {"direction": direction, "prob_up": prob, "confidence": round(abs(prob - .5) * 2, 4),
            "reasons": [], "pump_flag": 0, "earnings_ahead": 0}


def test_misses_pattern_is_found_and_cancels_matching_up_calls(monkeypatch):
    from tracker import mistakes as mk
    r = _miss_fit(monkeypatch, _miss_data())
    v = r["horizons"]["1d"]
    assert v["on"]["up"] and v["patterns"]["up"]["checks"][0]["check"] == "day_up_10"
    late = "2030-01-01"
    bad = mk.second_look(_call("up", .53), {"ret_1d": 0.2}, late, "1d", r)
    good = mk.second_look(_call("up", .53), {"ret_1d": 0.0}, late, "1d", r)
    assert bad["direction"] == "down" and bad["prob_up"] < 0.5 and bad["reasons"][-1]["flipped"]
    assert bad["reasons"][-1]["because"] == ["Up more than 10% on the day"]
    assert good["direction"] == "up" and good["prob_up"] > 0.53
    down = mk.second_look(_call("down", .499), {"ret_1d": 0.2}, late, "1d", {**r, "horizons": {
        "1d": {**v, "on": {"down": True}, "fits": {"down": [2.0] + [0.0] * len(mk.NAMES)}}}})
    assert down["direction"] == "down" and down["prob_up"] < 0.5  # never turned into a buy


def test_misses_are_never_applied_to_days_the_fit_has_seen(monkeypatch):
    from tracker import mistakes as mk
    r = _miss_fit(monkeypatch, _miss_data())
    p = _call("up", .53)
    assert mk.second_look(p, {"ret_1d": 0.2}, "2024-06-03", "1d", r) == p
    assert mk.second_look(p, {"ret_1d": 0.2}, "2030-01-01", "1d", None) == p


def test_misses_walk_forward_ignores_the_future():
    """Changing results after a test block must not change what the fit says inside it."""
    from tracker import mistakes as mk
    import numpy as np
    df = _miss_data()
    seen = []
    orig = mk._fit
    try:
        mk._fit = lambda X, y, off: seen.append(y.sum()) or orig(X, y, off)
        mk.walk_forward(df, "1d")
        a, seen[:] = list(seen), []
        cut = np.unique(df["date"])[mk.MIN_TRAIN_DAYS - mk.GAP_DAYS]
        df.loc[df["date"] >= cut, "ret:1d"] = 0.05
        mk.walk_forward(df, "1d")
    finally:
        mk._fit = orig
    assert a[0] == seen[0] and a[1] != seen[1]


def test_misses_dataset_and_daily_predictions_use_the_second_look(conn, monkeypatch):
    from tracker import mistakes as mk
    df = mk.dataset(conn, ["AAA"])
    assert len(df) and df.groupby("date").size().max() <= mk.TOP_PER_DAY and df["p:1d"].between(0, 1).all()
    fits = {d: [-3.0] + [0.0] * len(mk.NAMES) for d in ("up", "down")}
    monkeypatch.setattr(mk, "load", lambda path=None: {
        "known_by": "2000-01-01", "checks": mk.NAMES,
        "horizons": {h: {"on": {"up": True, "down": True}, "fits": fits, "test": {}, "patterns": {}}
                     for h in config.HORIZONS}})
    _lock_one(conn)
    for direction, reasons in conn.execute("SELECT direction, reasons FROM predictions"):
        assert direction == "down" and json.loads(reasons)[-1]["rule"] == mk.RULE
    assert db.verify_chain(conn)[0]
