"""SQLite storage. Predictions and outcomes are append-only: triggers block edits and deletes."""
import hashlib
import json
import sqlite3

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    ticker TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS splits (
    ticker TEXT, date TEXT, ratio REAL, PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS filings (
    accession TEXT PRIMARY KEY, ticker TEXT, form TEXT, filed TEXT, items TEXT,
    insider_buy_shares REAL DEFAULT 0, insider_sell_shares REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS filings_ticker ON filings (ticker, filed);
CREATE TABLE IF NOT EXISTS reddit_daily (
    ticker TEXT, date TEXT, mentions INTEGER, score INTEGER, sentiment REAL,
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS trends_daily (
    ticker TEXT, date TEXT, interest REAL, PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS short_volume (
    ticker TEXT, date TEXT, short_volume REAL, total_volume REAL, PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS earnings (   -- earnings reports, keyed by the first session to react
    ticker TEXT, react_date TEXT, report_date TEXT, eps_estimate REAL, eps_actual REAL,
    surprise_pct REAL, fetched_at TEXT, PRIMARY KEY (ticker, react_date)
);
CREATE TABLE IF NOT EXISTS news (   -- company headlines, collected daily from Yahoo
    ticker TEXT, published TEXT, title TEXT, publisher TEXT, url TEXT, tone REAL,
    PRIMARY KEY (ticker, url)
);
CREATE TABLE IF NOT EXISTS stocktwits_daily (
    ticker TEXT, date TEXT, messages INTEGER, bullish INTEGER, bearish INTEGER, watchers INTEGER,
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS float_shares (
    ticker TEXT, date TEXT, float_shares REAL, PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS ticker_info (
    ticker TEXT PRIMARY KEY, sector TEXT, industry TEXT, updated TEXT
);
CREATE TABLE IF NOT EXISTS borrow (   -- Interactive Brokers stock-loan snapshot
    ticker TEXT, date TEXT, fee_rate REAL, available REAL, PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS options_daily (   -- nearest two expiries, summed
    ticker TEXT, date TEXT, call_volume REAL, put_volume REAL, call_oi REAL, put_oi REAL,
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS short_interest (
    ticker TEXT, date TEXT, short_pct_float REAL, days_to_cover REAL, PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,          -- UTC time the prediction was locked
    as_of TEXT NOT NULL,               -- last trading day whose data was used
    ticker TEXT NOT NULL,
    horizon TEXT NOT NULL,             -- '1d' or '1w'
    direction TEXT NOT NULL,           -- 'up' or 'down'
    prob_up REAL NOT NULL,
    confidence REAL NOT NULL,          -- 0..1
    base_close REAL NOT NULL,
    signals TEXT NOT NULL,             -- JSON: the signal values used
    reasons TEXT NOT NULL,             -- JSON: rules that fired and their weight
    pump_flag INTEGER NOT NULL DEFAULT 0,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL,
    UNIQUE (as_of, ticker, horizon)
);
CREATE TABLE IF NOT EXISTS outcomes (
    prediction_id INTEGER PRIMARY KEY REFERENCES predictions(id),
    resolved_at TEXT NOT NULL,
    target_date TEXT NOT NULL,
    target_close REAL NOT NULL,
    actual_return REAL NOT NULL,
    market_return REAL,
    correct INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS buzz (
    ticker TEXT, date TEXT, mentions INTEGER, mentions_prev INTEGER, upvotes INTEGER, rank INTEGER,
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS selections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    as_of TEXT NOT NULL,
    ticker TEXT NOT NULL,
    rank INTEGER NOT NULL,
    score REAL NOT NULL,
    reasons TEXT NOT NULL,   -- JSON list of plain-English reasons it was picked
    detail TEXT NOT NULL,    -- JSON: the numbers behind the pick
    UNIQUE (as_of, ticker)
);
CREATE TRIGGER IF NOT EXISTS selections_no_update BEFORE UPDATE ON selections
BEGIN SELECT RAISE(ABORT, 'picks are locked and cannot be edited'); END;
CREATE TRIGGER IF NOT EXISTS selections_no_delete BEFORE DELETE ON selections
BEGIN SELECT RAISE(ABORT, 'picks are locked and cannot be deleted'); END;
CREATE TABLE IF NOT EXISTS weights (   -- rule weights used each day, learned from past calls
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    as_of TEXT NOT NULL,
    horizon TEXT NOT NULL,
    rule TEXT NOT NULL,
    start_weight REAL NOT NULL,
    weight REAL NOT NULL,
    n INTEGER NOT NULL,        -- checked calls where the rule fired
    n_right INTEGER NOT NULL,  -- of those, how many moved the way the rule leans
    UNIQUE (as_of, horizon, rule)
);
CREATE TRIGGER IF NOT EXISTS weights_no_update BEFORE UPDATE ON weights
BEGIN SELECT RAISE(ABORT, 'weights are locked and cannot be edited'); END;
CREATE TRIGGER IF NOT EXISTS weights_no_delete BEFORE DELETE ON weights
BEGIN SELECT RAISE(ABORT, 'weights are locked and cannot be deleted'); END;
CREATE TABLE IF NOT EXISTS wiki_articles (   -- English Wikipedia article for a ticker ('' = none)
    ticker TEXT PRIMARY KEY, article TEXT, checked TEXT
);
CREATE TABLE IF NOT EXISTS wiki_views (   -- daily Wikipedia page views
    ticker TEXT, date TEXT, views INTEGER, PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS trends_weekly (   -- Google Trends weekly search interest (5-year pulls)
    ticker TEXT, date TEXT, interest REAL, PRIMARY KEY (ticker, date)
);
-- The chatter-only picker keeps its own locked log, separate from the main picker's.
CREATE TABLE IF NOT EXISTS chatter_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL, as_of TEXT NOT NULL, ticker TEXT NOT NULL, horizon TEXT NOT NULL,
    direction TEXT NOT NULL, prob_up REAL NOT NULL, confidence REAL NOT NULL,
    base_close REAL NOT NULL, signals TEXT NOT NULL, reasons TEXT NOT NULL,
    pump_flag INTEGER NOT NULL DEFAULT 0, prev_hash TEXT NOT NULL, hash TEXT NOT NULL,
    UNIQUE (as_of, ticker, horizon)
);
CREATE TABLE IF NOT EXISTS chatter_outcomes (
    prediction_id INTEGER PRIMARY KEY REFERENCES chatter_predictions(id),
    resolved_at TEXT NOT NULL, target_date TEXT NOT NULL, target_close REAL NOT NULL,
    actual_return REAL NOT NULL, market_return REAL, correct INTEGER NOT NULL
);
CREATE TRIGGER IF NOT EXISTS chatter_predictions_no_update BEFORE UPDATE ON chatter_predictions
BEGIN SELECT RAISE(ABORT, 'predictions are locked and cannot be edited'); END;
CREATE TRIGGER IF NOT EXISTS chatter_predictions_no_delete BEFORE DELETE ON chatter_predictions
BEGIN SELECT RAISE(ABORT, 'predictions are locked and cannot be deleted'); END;
CREATE TRIGGER IF NOT EXISTS chatter_outcomes_no_update BEFORE UPDATE ON chatter_outcomes
BEGIN SELECT RAISE(ABORT, 'outcomes are final'); END;
CREATE TRIGGER IF NOT EXISTS chatter_outcomes_no_delete BEFORE DELETE ON chatter_outcomes
BEGIN SELECT RAISE(ABORT, 'outcomes are final'); END;
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT, step TEXT, status TEXT, detail TEXT
);
CREATE TABLE IF NOT EXISTS backtest (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, summary TEXT
);

CREATE TRIGGER IF NOT EXISTS predictions_no_update BEFORE UPDATE ON predictions
BEGIN SELECT RAISE(ABORT, 'predictions are locked and cannot be edited'); END;
CREATE TRIGGER IF NOT EXISTS predictions_no_delete BEFORE DELETE ON predictions
BEGIN SELECT RAISE(ABORT, 'predictions are locked and cannot be deleted'); END;
CREATE TRIGGER IF NOT EXISTS outcomes_no_update BEFORE UPDATE ON outcomes
BEGIN SELECT RAISE(ABORT, 'outcomes are final'); END;
CREATE TRIGGER IF NOT EXISTS outcomes_no_delete BEFORE DELETE ON outcomes
BEGIN SELECT RAISE(ABORT, 'outcomes are final'); END;
"""

HASH_FIELDS = ("created_at", "as_of", "ticker", "horizon", "direction", "prob_up",
               "confidence", "base_close", "signals", "reasons", "pump_flag")


def connect(path=None):
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def row_hash(prev_hash, row):
    payload = json.dumps({k: row[k] for k in HASH_FIELDS}, sort_keys=True)
    return hashlib.sha256((prev_hash + payload).encode()).hexdigest()


def last_hash(conn, table="predictions"):
    r = conn.execute(f"SELECT hash FROM {table} ORDER BY id DESC LIMIT 1").fetchone()
    return r["hash"] if r else "genesis"


def verify_chain(conn, table="predictions"):
    """Return (ok, count). Any edit to a stored prediction breaks the chain."""
    prev = "genesis"
    n = 0
    for r in conn.execute(f"SELECT * FROM {table} ORDER BY id"):
        if r["prev_hash"] != prev or row_hash(prev, r) != r["hash"]:
            return False, n
        prev = r["hash"]
        n += 1
    return True, n


def log_run(conn, step, status, detail=""):
    from datetime import datetime, timezone
    conn.execute("INSERT INTO runs (started_at, step, status, detail) VALUES (?,?,?,?)",
                 (datetime.now(timezone.utc).isoformat(timespec="seconds"), step, status,
                  str(detail)[:500]))
    conn.commit()
