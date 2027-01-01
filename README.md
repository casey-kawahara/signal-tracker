# Signal Tracker

Live page: https://stockpicker.1amexperiments.com (practice run at `/replay/`).

An experiment: can free "alternative" signals (Reddit buzz, SEC filings, short-sale volume,
Google Trends, price and volume patterns) predict short-term moves in small-cap and penny stocks?

Every weekday before the US market opens, the tracker:

1. **Collects** the latest data for a 10-stock watchlist (all free sources, no paid APIs).
2. **Scores** earlier predictions whose horizon has passed.
3. **Locks** new predictions for each stock: up or down, next day and next week, with a
   probability, a confidence level, the rules that fired and every signal value it used.
4. **Rebuilds** a scorecard page that compares the hit rate against baselines that need no skill.

Predictions can never be edited after the fact: the database blocks updates and deletes, each
row is hash-chained to the one before it (`python -m tracker verify` checks this), and the daily
commit on GitHub timestamps everything publicly.

## Data sources

| Source | What it gives | Notes |
| --- | --- | --- |
| Yahoo Finance (`yfinance`) | Daily prices, volume, splits, short % of float | Unofficial but free |
| Yahoo Finance: market mood | Small caps as a group (IWM) and the VIX fear index | Same feed; 3 years of history, so the backtest covers it |
| Yahoo Finance: news | Latest company headlines, scored good or bad by a word list | No history, so it builds up from day one |
| Yahoo Finance: float | Shares available to trade, alongside short % of float | Snapshot each day |
| StockTwits | Share of the past day's posts tagged Bullish vs Bearish | Free public API, no key; may block cloud servers |
| Yahoo Finance: options | Call/put volume and open interest, nearest two expiries | Snapshot; many small stocks have no options |
| Yahoo Finance: sector | Each pick's sector, compared with its sector fund (XBI, XLK, ...) | Sector fund prices have history, so the backtest covers it |
| Interactive Brokers | Cost to borrow shares for shorting, and shares left to borrow | Free public FTP file (user `shortstock`); snapshot |
| Yahoo Finance: earnings dates | Past and upcoming earnings reports, with EPS surprise | Scraped by `yfinance`, can break if Yahoo changes the page |
| SEC EDGAR | 8-K events, offering filings (S-1, S-3, 424B), Form 4 insider buys and sells | Needs a contact email in `SEC_USER_AGENT` |
| Reddit | Daily mention counts and a simple bullish/bearish word score | Best with a free Reddit app (see below). No history, so it builds up from day one |
| FINRA | Daily short-sale volume | Free daily files |
| Google Trends (`pytrends`) | Search interest for "TICKER stock" | Unofficial, sometimes rate-limited |

If a source fails on a given day, the others still run and its rules simply don't fire.

## The rules

The predictor is a small set of readable rules in [`tracker/model.py`](tracker/model.py). Each one
nudges the odds of the stock closing higher. Examples: a **pump pattern** (buzz or volume spike
plus a big price jump with no filing behind it) leans down; a recent **offering filing**
leans down; **insider buying** leans up; **earnings** rules lean the way a
stock just moved on its report (post-earnings drift). **News** rules lean with clearly good or bad
headlines, and a jump with a real headline behind it isn't treated as a pump. A **squeeze setup**
(heavily shorted, small float, rising on volume) leans up, and an all-bullish StockTwits crowd after
a big run-up leans down. When an earnings report lands before a call
is checked, the call is pulled halfway back toward a coin flip. The backtest shows how each rule
did on its own, so weak ones can be dropped or reweighted.

### Learning from its own calls

The weights in `model.py` are only starting points. Each morning, before locking new calls,
[`tracker/learn.py`](tracker/learn.py) checks every call whose result is known: when a rule fired,
did the stock move the way the rule leans? Rules that keep being right gain weight, rules that
keep being wrong lose it (down to 0, switched off). It learns slowly on purpose: each rule starts
as if it had 60 days of results at its starting strength, a whole day of calls counts as one
result (they move together with the market), results fade to half weight after 90 days, and a
weight never flips direction or grows past 2× its start. The base "small caps drift down" rate is
not learned. The weights used each day are saved in the append-only `weights` table, every call
records the weight each rule had, and the page's "How the picker is learning" panel shows the
current weights, their day-by-day history, and whether the learned weights beat the starting ones.
The backtest still tests the starting weights.

### Learning from wrong calls (`python -m tracker mistakes-fit`)

[`tracker/mistakes.py`](tracker/mistakes.py) looks at what whole wrong calls have in common, next to
the calls that were right. It replays the rules on three years of unusual stock-days (about 17,000
calls), learns which of 35 plain facts go with being wrong, and gives each new call a second look.
An "up" call that resembles past misses is turned down; a "down" call can gain or lose confidence but never
turns up. It refits weekly in the daily run and switches itself off if it stops helping.

First result (Dec 2026, next day): "up" calls go wrong most when the stock is already running
(opened 10%+ higher 64% wrong, up 10%+ on the day 61%, vs 54% usually). "Down" calls go wrong most on
quiet days that close near the low (48% vs 45%). On calls the fit hadn't seen (Feb 2025 to Dec 2026),
the "up" calls it kept rose 48% of the time and the ones it cancelled 42%, with the same gap direction
in both halves. Overall calls right went from 54.1% to 54.8%; always guessing "down" was still 55.3%.
Several versions were tried before this one, so expect the live gain to be smaller. An earlier version
that also learned the average result cancelled almost every "up" call, so that part is left out.

## Fitted weights (`python -m tracker fit`)

Fits the rule weights to about two years of history, pulled toward the hand-set weights and never
flipping a rule's direction, then tests them on the most recent year, which the fit never sees.
The fitted weights are worth switching to only if they beat both the hand-set weights and the
best simple guess (always up or always down) on that year. Results go to
`data/fitted_weights.json`; live calls are not changed by this command.

First run (Dec 2026, 125 stocks, test year Dec 2025 to Dec 2026): fitted 54.1% (next day) and
56.1% (next week) vs hand-set 51.9% / 53.3%, but "always down" was right 54.7% / 57.2%, so the
hand-set weights stay. Rules with real signal: dilution, pump pattern, earnings drift, oversold
bounces. Eight rules fitted to about zero and were removed (uptrend, downtrend, overbought,
reverse split, market tailwind/headwind, fear spike, shelf registration). Without them the
hand-set weights score 54.1% / 56.3% on the test year (up from 51.9% / 53.3%), and the picker
makes far fewer "likely up" calls.

## Big-move odds and long shots (`python -m tracker bigmove-fit`)

In mid-December several stocks called "likely down" closed 15%+ higher the next day. On three
years of history (217 stocks), the stocks that jump 15%+ are the same kind that crash 15%+:
fresh runners, beaten-down names, cheap shares, heavy volume. Price data spots a coming big move
well (AUC 0.79 next day) but barely tells which way, and runners usually still close lower, so
the up/down calls are unchanged. Instead `tracker/bigmove.py` gives every pick its chance of a
15%+ jump and of a 15%+ drop, locked with the call, and the page lists the three best "Long
shots". Test year (Dec 2025 to Dec 2026): jump odds held up (said 12% -> 13%, 17% -> 17%; the
top bucket overstated), while drops ran about twice the stated odds in that falling year.
Live results show in "Big moves" under More details. Weights: `data/bigmove_weights.json`.

## Chatter-only picker (`/chatter/`)

A second picker calls the same stocks using only what people say and look up: Reddit mentions
(ApeWisdom), StockTwits bullish/bearish tags and Google searches. Prices are
used only to check its calls. It keeps its own locked, hash-chained log (`chatter_predictions`),
and its page compares it head to head with the main picker.

Only Google searches have years of history. `scripts/fetch_chatter_history.py` (run by the
"Fetch chatter history" workflow) saves it to `data/chatter/`, and
`python -m tracker chatter-backtest` fits the search rules on two years and tests them on the
latest. First result (Dec 2026, 117 stocks): 55.5% next day and 58.8% next week, the same as
always guessing "down". Stocks rose about as often after a search spike as after a quiet week. Reddit and StockTwits rules have hand-set weights and are judged on live
calls only.

## Scorecard

The page in `docs/index.html` shows:

- Hit rate per horizon, overall and for the last 20 trading days
- The same against **always "up"** and **follow the market** (predict each stock moves the way SPY just did)
- Size of moves: average return from following the calls vs buy-and-hold and SPY,
  and the average move when right vs when wrong
- Hit rate by confidence level, today's calls with reasons, flagged pump patterns,
  and the backtest with per-rule results

## Setup (one time)

1. **Add a secret** in *Settings → Secrets and variables → Actions*:
   - `SEC_USER_AGENT`: a name and email, e.g. `signal-tracker you@example.com` (SEC requires this)
   - Optional, for reliable Reddit data: create a "script" app at
     <https://www.reddit.com/prefs/apps> and add `REDDIT_CLIENT_ID` and `REDDIT_CLIENT_SECRET`.
2. **Turn on the page** in *Settings → Pages*: source "Deploy from a branch", branch `main`,
   folder `/docs`. (GitHub Pages on a private repo needs a paid plan; otherwise open
   `docs/index.html` from a clone.)
3. **Run it once** from *Actions → Daily predictions → Run workflow*. The first run downloads
   three years of prices and runs the backtest. After that it runs each weekday at 12:30 UTC.

## Running locally

```bash
pip install -r requirements.txt
export SEC_USER_AGENT="signal-tracker you@example.com"
python -m tracker daily      # collect, score, predict, rebuild the page
python -m tracker backtest   # replay the rules over past data
python -m tracker verify     # check no prediction was changed
open docs/index.html
```

Try it with fake data and no internet: `python scripts/demo.py` writes `demo/index.html`.
Tests: `pip install pytest && pytest`.

To change the watchlist, edit `WATCHLIST` in [`tracker/config.py`](tracker/config.py).

## Page design

Design rules for the page live in [DESIGN.md](DESIGN.md). Read them before changing `tracker/template.html`.

## Honest caveats

- Small samples swing a lot. Expect a few weeks before the hit rate means anything.
- The backtest has no Reddit or short-volume history, and uses today's watchlist, so stocks
  that collapsed and delisted are missing (survivorship bias).
- This is a research experiment, not investment advice.
