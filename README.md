# edgecheck

**Is your backtest's edge in the rules, or in the names?**

A strategy that trades NVDA, AAPL and MSFT over the last few years will look
good almost whatever its rules are. edgecheck runs your strategy again,
unchanged, on baskets of other stocks that were in the S&P 500 when your
backtest started. If the result survives, your rules carry it. If it collapses,
the names you picked did.

It runs on your machine, uses only free data (Wikipedia and Yahoo Finance) and
sends nothing anywhere.

## Install

```bash
pip install git+https://github.com/Ejk216/edgecheck
```

## Two tests

**The names test** needs no code. It asks how unusual your tickers were: their
equal-weight holding against random baskets of the same size.

```bash
edgecheck names NVDA AAPL MSFT --start 2023-01-03 --end 2025-12-31
```

**The rules test** runs your strategy's own code on other names.

```bash
edgecheck rules my_strategy.py --tickers NVDA,AAPL,MSFT --start 2023-01-03 --end 2025-12-31
```

A strategy file defines one function:

```python
def weights(prices):
    # prices: adjusted closes, one column per ticker, one row per day.
    # Return weights (floats) or booleans (True = hold, held equally).
    return prices > prices.rolling(50).mean()
```

`generate_signals(prices) -> (entries, exits)` in the vectorbt style also
works. Take a second argument to get `data.open`, `data.high`, `data.low` and
`data.volume` as well. The file runs as your own code, unsandboxed.

## What a run looks like

The names test from above, run on 8 December 2026:

```text
$ edgecheck names NVDA AAPL MSFT --start 2023-01-03 --end 2025-12-31
edgecheck: names test, uniform placebo, 50 draws, seed 1
Window 2023-01-03 to 2025-12-31, costs 5 bps per trade

Your names (3): NVDA AAPL MSFT
  Sharpe 1.85   annual return 62.7%   max drawdown -29.1%   752 sessions

The same equal-weight holding on random members of the S&P 500 on 2023-01-03 (pool of 475 names):
  median Sharpe 0.50   10th to 90th percentile 0.04 to 1.23
  placebo runs at or above yours: 0 of 50
  Sharpe kept on other names: 27% (holds at 65% or more)

VERDICT: FAILS. On other names it keeps 27% of its Sharpe ratio (needs 65%): the result depends on the names.

Notes:
  - 26 of 504 members on the start date have too little price data to be drawn (most no longer trade), so the pool leans toward survivors.
  - The names test holds each name equally and never trades. It asks only how unusual the names are, not whether any rule works.
```

Holding those three stocks looked like skill. Fifty random baskets from the
same index on the same day kept about a quarter of it. Your numbers will
differ a little as Yahoo and Wikipedia revise their data.

## The verdict

| Verdict | Meaning |
|---|---|
| **HOLDS** | The median placebo Sharpe ratio is at least 65% of your own. |
| **FAILS** | It is less: the result depends on which names you picked. |
| **NO EDGE** | Your own Sharpe ratio is not positive, so there is nothing to attribute. |
| **UNMEASURED** | Your own run failed, or fewer than half the placebo runs could be measured. A gap, not a failure. |

The 65% is the share of its backtest Sharpe a strategy is commonly required to
keep when it moves to paper trading; here the change is of names, not dates.

`--matched` asks a harder question. Instead of any member, each of your names
is swapped for one of its nearest peers on the start date: same sector, then
closest on volatility and return over the year before and on dollar volume.
A strategy that holds against matched peers is using its rules, not just a
kind of stock.

## How the backtest works

Every basket, yours and the placebos, goes through the same small backtest,
so only the names differ:

- A weight decided on the close of day *t* is entered at the open of *t+1*.
- Costs are 5 bps of the amount traded by default (`--cost-bps`).
- Rows whose weights add up to more than 1 are scaled down; nothing is levered.
- Your strategy gets 252 sessions of history before `--start` (`--warmup`);
  only the window is scored.
- In the rules test, your strategy is also re-run on data cut short at three
  dates. If its earlier weights change, it is reading the future, and the
  report says so.

## Limits, stated plainly

- **The pool is mostly survivors.** Yahoo has little data for companies that
  no longer trade. The report says how many start-date members had to be left
  out. Pass `--prices-dir` with your own CSVs if you have better data.
- **The index history comes from Wikipedia** ("Historical components of the
  S&P 500"), which anyone can edit and which records a company's ticker on the
  day it left. Pass `--members` with your own list if you have one.
- **Sectors are today's**, not the start date's.
- **Placebo baskets are random.** Change `--seed` and the numbers move a
  little. Use more `--draws` for a steadier median.

Prior work: the idea of testing trading agents on universes drawn from the
historical S&P 500 appears in Li, Kim, Cucuringu and Ma (2025). edgecheck
applies it as a paired test: the same code, on its own names and on others.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e '.[test]'
.venv/bin/pytest -m 'not network'     # offline
.venv/bin/pytest                      # also checks the Wikipedia rebuild
```

## License

Apache License 2.0; see LICENSE and NOTICE.

Not investment advice.
