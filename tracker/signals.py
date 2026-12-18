"""Turn raw data into per-day signals. Every value for day D uses only data known by D's close,
so the same code drives live predictions and the backtest without peeking ahead."""
import numpy as np
import pandas as pd

from . import config


def _series(conn, sql, ticker, cols):
    df = pd.read_sql_query(sql, conn, params=(ticker,))
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def _zscore(s, window=20, min_periods=5):
    prior = s.shift(1)
    mean = prior.rolling(window, min_periods=min_periods).mean()
    std = prior.rolling(window, min_periods=min_periods).std()
    return (s - mean) / std.replace(0, np.nan)


def _rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _window_count(dates, events, days):
    """For each date, count events in the trailing `days` calendar days (inclusive)."""
    if len(events) == 0:
        return pd.Series(0.0, index=dates)
    ev = np.sort(events.values.astype("datetime64[D]"))
    d = dates.values.astype("datetime64[D]")
    hi = np.searchsorted(ev, d, side="right")
    lo = np.searchsorted(ev, d - np.timedelta64(days - 1, "D"), side="left")
    return pd.Series((hi - lo).astype(float), index=dates)


def _window_sum(dates, events, values, days):
    if len(events) == 0:
        return pd.Series(0.0, index=dates)
    order = np.argsort(events.values)
    ev = events.values[order].astype("datetime64[D]")
    cs = np.concatenate([[0.0], np.cumsum(np.asarray(values, float)[order])])
    d = dates.values.astype("datetime64[D]")
    hi = np.searchsorted(ev, d, side="right")
    lo = np.searchsorted(ev, d - np.timedelta64(days - 1, "D"), side="left")
    return pd.Series(cs[hi] - cs[lo], index=dates)


def _close(conn, ticker):
    df = pd.read_sql_query("SELECT date, close FROM prices WHERE ticker=? ORDER BY date", conn,
                           params=(ticker,))
    return pd.Series(df["close"].values, index=pd.to_datetime(df["date"]), dtype=float)


def sector_fund(conn, ticker):
    r = conn.execute("SELECT sector, industry FROM ticker_info WHERE ticker=?", (ticker,)).fetchone()
    if not r:
        return None
    return config.SECTOR_FUNDS.get(r[1]) or config.SECTOR_FUNDS.get(r[0])


def market_context(conn):
    """How small stocks as a group and the market's fear gauge stood at each close."""
    out = pd.DataFrame()
    iwm = _close(conn, config.SMALL_CAP_TICKER)
    if len(iwm):
        out["mkt_ret_5d"] = iwm.pct_change(5)
        out["mkt_dist_ma20"] = iwm / iwm.rolling(20).mean() - 1
    vix = _close(conn, config.FEAR_TICKER)
    if len(vix):
        out = out.join(pd.DataFrame({"vix": vix, "vix_chg_5d": vix.pct_change(5)}), how="outer")
    return out


def _earnings(conn, ticker, f):
    """Days until the next earnings reaction, and how the stock moved on its latest one."""
    ev = pd.read_sql_query("SELECT react_date, surprise_pct FROM earnings WHERE ticker=? "
                           "ORDER BY react_date", conn, params=(ticker,))
    n = len(f)
    nxt = np.full(n, np.nan)
    move = np.full(n, np.nan)
    surprise = np.full(n, np.nan)
    if len(ev):
        days = f.index.values.astype("datetime64[D]")
        er = pd.to_datetime(ev["react_date"]).values.astype("datetime64[D]")
        close = f["close"].values
        # next report strictly after each close, counted in weekdays
        j = np.searchsorted(er, days, side="right")
        has = j < len(er)
        nxt[has] = np.busday_count(days[has], er[j[has]])
        # latest report that has already traded, if within the last 3 sessions
        k = np.searchsorted(er, days, side="right") - 1
        pos = {d: i for i, d in enumerate(days)}
        for i in range(n):
            if k[i] < 0:
                continue
            r = pos.get(er[k[i]])
            if r is None or r == 0 or i - r > 2:
                continue
            move[i] = close[r] / close[r - 1] - 1
            surprise[i] = ev["surprise_pct"].iloc[k[i]]
    f["earnings_next_days"] = nxt
    f["earnings_move"] = move
    f["earnings_surprise"] = surprise


def _news(conn, ticker, f):
    """Headlines since the previous session's date (the latest row also takes anything newer),
    and their average tone."""
    nw = pd.read_sql_query("SELECT published, tone FROM news WHERE ticker=?", conn, params=(ticker,))
    n = len(f)
    cnt = np.zeros(n)
    tone = np.full(n, np.nan)
    if len(nw):
        ny = pd.to_datetime(nw["published"], utc=True).dt.tz_convert("America/New_York")
        eff = ny.dt.tz_localize(None).values.astype("datetime64[D]")
        order = np.argsort(eff)
        eff, tones = eff[order], nw["tone"].values[order]
        days = f.index.values.astype("datetime64[D]")
        hi = np.searchsorted(eff, days, side="right")
        hi[-1] = len(eff)
        lo = np.concatenate([[0], np.searchsorted(eff, days[:-1], side="right")])
        for i in range(n):
            if hi[i] > lo[i]:
                cnt[i] = hi[i] - lo[i]
                tone[i] = float(np.mean(tones[lo[i]:hi[i]]))
        # before collection started there's no way to know, so leave it unknown
        first = eff[0]
        cnt[days < first] = np.nan
    else:
        cnt[:] = np.nan
    f["news_count"] = cnt
    f["news_tone"] = tone


def build(conn, ticker):
    px = _series(conn, "SELECT date, open, high, low, close, volume FROM prices WHERE ticker=? "
                       "ORDER BY date", ticker, ["open", "high", "low", "close", "volume"])
    if len(px) < 30:
        return pd.DataFrame()
    f = pd.DataFrame(index=px.index)
    c, v = px["close"], px["volume"]
    f["close"] = c
    f["ret_1d"] = c.pct_change()
    f["ret_5d"] = c.pct_change(5)
    f["ret_20d"] = c.pct_change(20)
    f["dist_ma20"] = c / c.rolling(20).mean() - 1
    f["rsi14"] = _rsi(c)
    f["volume_z"] = _zscore(np.log1p(v))
    f["dollar_volume"] = (c * v).rolling(20).mean()
    # Opening gap vs the prior close, and what the stock did after the open
    o = px["open"].where(px["open"] > 0)
    f["gap"] = o / c.shift(1) - 1
    f["after_open"] = c / o - 1
    # How wild the stock has been: daily swings and count of 15%+ days, past 20 sessions,
    # where it closed within the day's range (1 = at the high), and how far below its 20-day high
    daily = c.pct_change()
    f["vol20"] = daily.rolling(20, min_periods=10).std()
    f["big_days20"] = (daily.abs() > 0.15).astype(float).rolling(20, min_periods=1).sum()
    hi, lo = px["high"].where(px["high"] > 0), px["low"].where(px["low"] > 0)
    f["close_in_range"] = ((c - lo) / (hi - lo)).where(hi > lo)
    f["off_high20"] = 1 - c / hi.rolling(20, min_periods=5).max()

    # SEC filings (by filing date)
    fl = pd.read_sql_query("SELECT form, filed, items, insider_buy_shares b, insider_sell_shares s "
                           "FROM filings WHERE ticker=?", conn, params=(ticker,))
    fl["filed"] = pd.to_datetime(fl["filed"])
    idx = f.index
    is8k = fl["form"] == "8-K"
    items = fl["items"].fillna("")
    f["filings_3d"] = _window_count(idx, fl.loc[is8k | fl["form"].isin(config.DILUTION_FORMS),
                                                "filed"], 3)
    dil = fl["form"].isin(config.DILUTION_FORMS) | (is8k & items.str.contains("3.02"))
    f["dilution_30d"] = _window_count(idx, fl.loc[dil, "filed"], 30)
    f["shelf_365d"] = _window_count(idx, fl.loc[fl["form"].isin(config.SHELF_FORMS), "filed"], 365)
    f4 = fl[fl["form"] == "4"]
    f["insider_net_30d"] = (_window_sum(idx, f4["filed"], f4["b"], 30)
                            - _window_sum(idx, f4["filed"], f4["s"], 30))
    f["insider_buys_30d"] = _window_count(idx, f4.loc[f4["b"] > 0, "filed"], 30)

    # reverse splits (ratio < 1 means shares were consolidated)
    sp = pd.read_sql_query("SELECT date FROM splits WHERE ticker=? AND ratio < 1", conn,
                           params=(ticker,))
    rs_events = pd.to_datetime(sp["date"])
    rs_8k = fl.loc[is8k & items.str.contains("5.03"), "filed"]  # charter amendments, often splits
    f["reverse_split_60d"] = _window_count(idx, rs_events, 60)
    f["charter_change_60d"] = _window_count(idx, rs_8k, 60)

    # Reddit buzz from ApeWisdom (only exists from the day collection started)
    bz = _series(conn, "SELECT date, mentions, mentions_prev FROM buzz WHERE ticker=?",
                 ticker, ["mentions", "mentions_prev"])
    if not bz.empty:
        bz = bz.reindex(idx)
        f["mentions"] = bz["mentions"]
        f["mentions_z"] = _zscore(bz["mentions"].astype(float), min_periods=5)
        f["mention_jump"] = (bz["mentions"] + 3) / (bz["mentions_prev"] + 3)
    else:
        f["mentions"] = f["mentions_z"] = f["mention_jump"] = np.nan
    # Tone of Reddit posts (needs the optional Reddit app keys)
    rd = _series(conn, "SELECT date, sentiment FROM reddit_daily WHERE ticker=?", ticker,
                 ["sentiment"])
    f["sentiment"] = rd["sentiment"].reindex(idx) if not rd.empty else np.nan

    # Google Trends
    tr = _series(conn, "SELECT date, interest FROM trends_daily WHERE ticker=?", ticker,
                 ["interest"])
    if not tr.empty:
        s = tr["interest"].astype(float)
        f["trends_z"] = _zscore(s, window=30, min_periods=10).reindex(idx)
    else:
        f["trends_z"] = np.nan

    # FINRA short-sale share of volume
    sv = _series(conn, "SELECT date, short_volume, total_volume FROM short_volume WHERE ticker=?",
                 ticker, ["short_volume", "total_volume"])
    if not sv.empty:
        ratio = (sv["short_volume"] / sv["total_volume"].replace(0, np.nan)).reindex(idx)
        f["short_ratio"] = ratio
        f["short_ratio_z"] = _zscore(ratio, min_periods=5)
    else:
        f["short_ratio"] = f["short_ratio_z"] = np.nan

    si = _series(conn, "SELECT date, short_pct_float FROM short_interest WHERE ticker=?",
                 ticker, ["short_pct_float"])
    f["short_pct_float"] = (si["short_pct_float"].reindex(idx, method="ffill")
                            if not si.empty else np.nan)

    # Market mood: small caps as a group (IWM) and the VIX fear index, as of each close
    mc = market_context(conn)
    for k in ("mkt_ret_5d", "mkt_dist_ma20", "vix", "vix_chg_5d"):
        f[k] = mc[k].reindex(idx, method="ffill") if k in mc else np.nan

    # Earnings: next scheduled report, and the reaction to the latest one
    _earnings(conn, ticker, f)

    # News headlines (collected daily from the day this started)
    _news(conn, ticker, f)

    # Float size (shares available to trade)
    fs = _series(conn, "SELECT date, float_shares FROM float_shares WHERE ticker=?", ticker,
                 ["float_shares"])
    f["float_shares"] = (fs["float_shares"].reindex(idx, method="ffill") if not fs.empty
                         else np.nan)

    # Cost to borrow shares for shorting (Interactive Brokers), latest snapshot carried forward
    bw = _series(conn, "SELECT date, fee_rate, available FROM borrow WHERE ticker=?", ticker,
                 ["fee_rate", "available"])
    for k, col in (("borrow_fee", "fee_rate"), ("borrow_avail", "available")):
        f[k] = bw[col].reindex(idx, method="ffill", limit=3) if not bw.empty else np.nan

    # Options: volume vs open interest, nearest two expiries (that day's snapshot only)
    op = _series(conn, "SELECT date, call_volume, put_volume, call_oi, put_oi FROM options_daily "
                       "WHERE ticker=?", ticker, ["call_volume", "put_volume", "call_oi", "put_oi"])
    for k in ("call_volume", "put_volume", "call_oi", "put_oi"):
        f["opt_" + k] = op[k].reindex(idx) if not op.empty else np.nan

    # Sector: how the stock's sector fund is doing
    fund = sector_fund(conn, ticker)
    sc = _close(conn, fund) if fund else pd.Series(dtype=float)
    if len(sc):
        f["sector_ret_5d"] = sc.pct_change(5).reindex(idx, method="ffill")
        f["sector_dist_ma20"] = (sc / sc.rolling(20).mean() - 1).reindex(idx, method="ffill")
    else:
        f["sector_ret_5d"] = f["sector_dist_ma20"] = np.nan

    # StockTwits: share of tagged posts that were Bullish, past day
    st = _series(conn, "SELECT date, messages, bullish, bearish FROM stocktwits_daily WHERE ticker=?",
                 ticker, ["messages", "bullish", "bearish"])
    if not st.empty:
        st = st.reindex(idx)
        tagged = st["bullish"] + st["bearish"]
        f["st_tagged"] = tagged
        f["st_bull_ratio"] = st["bullish"] / tagged.where(tagged > 0)
    else:
        f["st_tagged"] = f["st_bull_ratio"] = np.nan
    return f


def latest(conn, ticker):
    f = build(conn, ticker)
    if f.empty:
        return None, None
    return f.index[-1].strftime("%Y-%m-%d"), f.iloc[-1]
