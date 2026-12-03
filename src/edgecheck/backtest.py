"""A small, plain backtest that every basket runs through, the own names and
the placebo names alike, so only the names differ between them.

Timing: a weight decided on the close of day t is entered at the open of
day t+1 and earns the open-to-open return from t+1 to t+2. Costs are charged
on the change in weights, in basis points of the amount traded.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable

import numpy as np
import pandas as pd

from .data import FIELDS, panel

TRADING_DAYS = 252
MIN_SESSIONS = 20


@dataclass
class Stats:
    sharpe: float | None          # None: not measurable (too short or no variance)
    annual_return: float | None
    max_drawdown: float | None
    sessions: int
    invested: float               # mean gross exposure over the window


def stats(returns: pd.Series, gross: pd.Series) -> Stats:
    r = returns.dropna()
    n = len(r)
    if n < MIN_SESSIONS:
        return Stats(None, None, None, n, float(gross.mean()) if len(gross) else 0.0)
    sd = r.std(ddof=1)
    sharpe = float(r.mean() / sd * math.sqrt(TRADING_DAYS)) if sd > 0 and np.isfinite(sd) else None
    equity = (1 + r).cumprod()
    annual = float(equity.iloc[-1] ** (TRADING_DAYS / n) - 1) if equity.iloc[-1] > 0 else -1.0
    dd = float((equity / equity.cummax() - 1).min())
    return Stats(sharpe, annual, dd, n, float(gross.mean()))


def to_weights(out, index: pd.Index, columns: list[str]) -> pd.DataFrame:
    """Turn what a strategy returned into target weights.

    Accepted:
      - a DataFrame of weights (floats) or of booleans (True = hold);
      - a tuple (entries, exits) of boolean DataFrames, vectorbt style: hold
        from an entry until the next exit.
    A row whose absolute weights add up to more than 1 is scaled down to 1, so
    booleans become equal weights and nothing is levered.
    """
    if isinstance(out, tuple) and len(out) == 2:
        entries, exits = (pd.DataFrame(x).reindex(index=index, columns=columns).fillna(False).astype(bool)
                          for x in out)
        pos = pd.DataFrame(np.nan, index=index, columns=columns)
        pos[exits] = 0.0
        pos[entries] = 1.0
        w = pos.ffill().fillna(0.0)
    elif isinstance(out, pd.DataFrame):
        w = out.reindex(index=index, columns=columns)
        w = w.astype(float).fillna(0.0)
    else:
        raise TypeError("a strategy must return a DataFrame of weights or a tuple (entries, exits)")
    w = w.replace([np.inf, -np.inf], 0.0)
    gross = w.abs().sum(axis=1)
    scale = (1.0 / gross).where(gross > 1.0, 1.0)
    return w.mul(scale, axis=0)


def call_strategy(fn: Callable, prices: pd.DataFrame, data: SimpleNamespace):
    n = len([p for p in inspect.signature(fn).parameters.values()
             if p.default is inspect.Parameter.empty
             and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
    return fn(prices, data) if n >= 2 else fn(prices)


def equal_weight(prices: pd.DataFrame) -> pd.DataFrame:
    """The names test's rule: hold every name, equally, whenever it trades."""
    return prices.notna()


@dataclass
class Run:
    stats: Stats
    returns: pd.Series
    weights: pd.DataFrame


def run(fn: Callable, frames: dict[str, pd.DataFrame], tickers: list[str], start, end,
        warmup: int = 252, cost_bps: float = 5.0) -> Run:
    """Run `fn` on `tickers` and score it on [start, end].

    The strategy is given up to `warmup` sessions before `start` so a rule
    with a lookback is not empty at the start; only [start, end] is scored.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    close = panel(frames, "Close", tickers)
    close = close[close.index <= end]
    first = close.index.searchsorted(start)
    close = close.iloc[max(0, first - warmup):]
    data = SimpleNamespace(**{f.lower(): panel(frames, f, tickers).reindex(close.index) for f in FIELDS})
    data.close = close

    weights = to_weights(call_strategy(fn, close.copy(), data), close.index, tickers)
    opens = data.open.where(data.open > 0)
    r = opens.pct_change(fill_method=None).fillna(0.0)
    held = weights.shift(2).fillna(0.0)
    # Traded at the open of t+1, charged on the first day the position earns (t+2).
    traded = weights.diff().fillna(weights).abs().sum(axis=1).shift(2).fillna(0.0)
    ret = (held * r).sum(axis=1) - traded * cost_bps / 1e4

    window = ret.index >= start
    return Run(stats(ret[window], held.abs().sum(axis=1)[window]), ret[window], weights)


def lookahead_check(fn: Callable, frames: dict[str, pd.DataFrame], tickers: list[str], start, end,
                    warmup: int = 252, cuts: int = 3) -> list[str]:
    """Re-run the strategy on data cut short at a few dates; every weight
    before a cut must be the same as in the full run. Returns the cut dates
    where it was not (empty: no look-ahead found at these cuts)."""
    full = run(fn, frames, tickers, start, end, warmup).weights
    idx = full.index[full.index >= pd.Timestamp(start)]
    if len(idx) < 10:
        return []
    bad = []
    for q in np.linspace(0.25, 0.75, cuts):
        cut = idx[int(len(idx) * q)]
        short = run(fn, frames, tickers, start, cut, warmup).weights
        a = full.loc[short.index]          # every row the short run saw, the cut day included
        b = short
        if not np.allclose(a.to_numpy(), b.to_numpy(), atol=1e-9, equal_nan=True):
            bad.append(str(cut.date()))
    return bad
