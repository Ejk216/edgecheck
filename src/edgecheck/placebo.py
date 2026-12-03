"""The placebo test: does a backtest's result survive on names it did not pick?

Run the strategy, unchanged, on its own names. Then run it again on baskets
of the same size whose stocks are swapped for others that were in the S&P 500
on the first day of the window. If the median placebo Sharpe ratio keeps at
least 65% of the strategy's own, the rule carries the result; if not, the
names it picked do.

Two ways to draw the swaps:
  uniform  any member on the start date (not one of the strategy's own names);
  matched  one of each name's nearest peers on the start date: same sector
           where known, then closest on volatility and return over the year
           before, and on median dollar volume over the 60 sessions before.
           This asks the harder question: is it the rule, or just the kind of
           stock it was given?
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import backtest as bt
from .data import PriceSource, Universe, yahoo_symbol

KEEP_SHARE = 0.65          # the share of its own Sharpe a strategy must keep
MIN_COVERAGE = 0.95        # a pool name must trade on 95% of the window's sessions
FEATURE_SESSIONS = 252
MIN_FEATURE_SESSIONS = 60
DOLLAR_VOLUME_SESSIONS = 60
FUND_KINDS = {"ETF", "MUTUALFUND", "INDEX"}


@dataclass
class Draw:
    tickers: list[str]
    stats: bt.Stats | None = None
    error: str | None = None

    @property
    def sharpe(self):
        return self.stats.sharpe if self.stats else None


@dataclass
class Result:
    mode: str
    arm: str
    start: pd.Timestamp
    end: pd.Timestamp
    seed: int
    cost_bps: float
    own_tickers: list[str]
    kept: list[str]
    replaced: list[str]
    own: bt.Stats | None
    own_error: str | None
    draws: list[Draw]
    pool_size: int
    members_on_start: int
    members_without_data: list[str]
    universe_source: str
    matched_fallbacks: int = 0
    lookahead_cuts: list[str] | None = None
    notes: list[str] = field(default_factory=list)

    # ---- the numbers the verdict rests on --------------------------------
    @property
    def placebo_sharpes(self) -> list[float]:
        return [d.sharpe for d in self.draws if d.sharpe is not None and math.isfinite(d.sharpe)]

    @property
    def median(self):
        s = self.placebo_sharpes
        return float(np.median(s)) if s else None

    def percentile(self, q):
        s = self.placebo_sharpes
        return float(np.percentile(s, q)) if s else None

    @property
    def at_or_above(self):
        own = self.own.sharpe if self.own else None
        return None if own is None else sum(s >= own for s in self.placebo_sharpes)

    @property
    def kept_share(self):
        own = self.own.sharpe if self.own else None
        if own is None or own <= 0 or self.median is None:
            return None
        return self.median / own

    @property
    def verdict(self) -> tuple[str, str]:
        own = self.own.sharpe if self.own else None
        if own is None:
            return "UNMEASURED", self.own_error or "the strategy's own run could not be measured"
        if len(self.placebo_sharpes) < len(self.draws) / 2 or not self.draws:
            return "UNMEASURED", (f"only {len(self.placebo_sharpes)} of {len(self.draws)} "
                                  "placebo runs could be measured")
        if own <= 0:
            return "NO EDGE", "the strategy's own Sharpe ratio is not positive, so there is nothing to attribute"
        if self.kept_share >= KEEP_SHARE:
            return "HOLDS", f"on other names it keeps {self.kept_share:.0%} of its Sharpe ratio (needs {KEEP_SHARE:.0%})"
        return "FAILS", (f"on other names it keeps {max(self.kept_share, 0):.0%} of its Sharpe ratio "
                         f"(needs {KEEP_SHARE:.0%}): the result depends on the names")


# --------------------------------------------------------------------------

def window_calendar(frames: dict[str, pd.DataFrame], tickers, start, end) -> pd.DatetimeIndex:
    """The window's sessions: dates on which at least half the names trade."""
    counts: dict = {}
    have = 0
    for t in tickers:
        f = frames.get(t)
        if f is None or not len(f):
            continue
        have += 1
        for d in f.index[(f.index >= start) & (f.index <= end)]:
            counts[d] = counts.get(d, 0) + 1
    return pd.DatetimeIndex(sorted(d for d, n in counts.items() if n >= max(1, have / 2)))


def has_full_history(frame: pd.DataFrame | None, calendar: pd.DatetimeIndex) -> bool:
    if frame is None or not len(frame) or not len(calendar):
        return False
    return frame.index.isin(calendar).sum() >= MIN_COVERAGE * len(calendar)


def features(frames, tickers, start) -> pd.DataFrame:
    """Volatility and return over the year before `start`, and log median
    dollar volume over the 60 sessions before it. A name with fewer than 60
    sessions before the start has no row."""
    rows = {}
    for t in tickers:
        f = frames.get(t)
        if f is None or not len(f):
            continue
        before = f[f.index < start].tail(FEATURE_SESSIONS)
        if len(before) < MIN_FEATURE_SESSIONS:
            continue
        c = before["Close"]
        r = c.pct_change().dropna()
        dv = (before["Close"] * before["Volume"]).tail(DOLLAR_VOLUME_SESSIONS).median()
        rows[t] = (r.std() * math.sqrt(252), c.iloc[-1] / c.iloc[0] - 1, math.log1p(max(dv, 0)))
    return pd.DataFrame.from_dict(rows, orient="index", columns=["vol", "ret", "logdv"])


def matched_peers(own: list[str], pool: list[str], feats: pd.DataFrame, sectors: dict[str, str],
                  neighbours: int) -> dict[str, list[str] | None]:
    """For each own name, its `neighbours` nearest pool names (same sector
    where both sectors are known). None: no features, so drawn uniformly."""
    pool_f = feats.reindex([p for p in pool if p in feats.index])
    if pool_f.empty:
        return {t: None for t in own}
    mu, sd = pool_f.mean(), pool_f.std(ddof=0).replace(0, 1)
    z = (pool_f - mu) / sd
    out = {}
    for t in own:
        if t not in feats.index:
            out[t] = None
            continue
        zt = (feats.loc[t] - mu) / sd
        cands = z
        sec = sectors.get(t)
        if sec:
            same = [p for p in z.index if sectors.get(p) == sec]
            if len(same) >= neighbours:
                cands = z.loc[same]
        dist = ((cands - zt) ** 2).sum(axis=1).sort_values()
        out[t] = list(dist.index[:neighbours])
    return out


def draw_baskets(own: list[str], replaced: list[str], pool: list[str], k: int, rng: np.random.Generator,
                 peers: dict[str, list[str] | None] | None = None) -> tuple[list[list[str]], int]:
    """k baskets: each replaced name swapped for a pool name, never one of the
    strategy's own and never twice in one basket. Returns the baskets and how
    many matched slots fell back to a uniform draw."""
    pool = [p for p in pool if p not in set(own)]
    if len(pool) < len(replaced):
        raise ValueError(f"the pool has {len(pool)} names, fewer than the {len(replaced)} to replace")
    baskets, fallbacks = [], 0
    for _ in range(k):
        used = set(t for t in own if t not in replaced)
        basket = []
        for t in own:
            if t not in replaced:
                basket.append(t)
                continue
            choice = None
            if peers is not None:
                options = [p for p in (peers.get(t) or []) if p not in used]
                if options:
                    choice = options[rng.integers(len(options))]
            if choice is None:
                if peers is not None:
                    fallbacks += 1
                options = [p for p in pool if p not in used]
                choice = options[rng.integers(len(options))]
            used.add(choice)
            basket.append(choice)
        baskets.append(basket)
    return baskets, fallbacks


def check(fn: Callable, tickers: list[str], start, end, universe: Universe, prices: PriceSource, *,
          mode: str = "rules", arm: str = "uniform", draws: int = 50, neighbours: int = 10,
          seed: int = 1, cost_bps: float = 5.0, warmup: int = 252, keep: list[str] | None = None,
          lookahead: bool = True, progress: Callable[[str], None] | None = None) -> Result:
    say = progress or (lambda _m: None)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    own = list(dict.fromkeys(yahoo_symbol(t) for t in tickers))
    members = list(universe.members)

    say(f"Loading prices for {len(set(own) | set(members))} tickers")
    frames = prices.get(list(dict.fromkeys(own + members)))
    calendar = window_calendar(frames, members or own, start, end)
    complete = [m for m in members if has_full_history(frames.get(m), calendar)]
    without = sorted(set(members) - set(complete))
    pool = [m for m in complete if m not in set(own)]

    keep = {yahoo_symbol(k) for k in (keep or [])}
    notes = []
    member_set = set(members)
    for t in own:
        if t in member_set or t in keep:
            continue
        kind = prices.kind(t)
        if kind in FUND_KINDS:
            keep.add(t)
            notes.append(f"{t} is a fund ({kind}); it is kept in every placebo basket.")
        else:
            notes.append(f"{t} was not an S&P 500 member on {start.date()}; it is replaced like the others.")
    replaced = [t for t in own if t not in keep]
    kept = [t for t in own if t in keep]

    result = Result(mode, arm, start, end, seed, cost_bps, own, kept, replaced, None, None, [],
                    len(pool), len(members), without, universe.source, notes=notes)
    if without:
        result.notes.append(
            f"{len(without)} of {len(members)} members on the start date have too little price data "
            "to be drawn (most no longer trade), so the pool leans toward survivors.")
    if arm == "matched" and not universe.sectors:
        result.notes.append("No sectors were available, so peers are matched on price history only.")
    elif arm == "matched":
        result.notes.append("Sectors are today's GICS sectors; a company's sector may have differed then.")

    say("Running the strategy on its own names")
    try:
        result.own = bt.run(fn, frames, own, start, end, warmup, cost_bps).stats
    except Exception as e:  # the strategy is the user's code
        result.own_error = f"the strategy raised {type(e).__name__}: {e}"
        return result
    if lookahead and mode == "rules":
        say("Checking for look-ahead")
        result.lookahead_cuts = bt.lookahead_check(fn, frames, own, start, end, warmup)

    rng = np.random.default_rng(seed)
    peers = None
    if arm == "matched":
        feats = features(frames, list(dict.fromkeys(own + pool)), start)
        peers = matched_peers(replaced, pool, feats, universe.sectors, neighbours)
    baskets, result.matched_fallbacks = draw_baskets(own, replaced, pool, draws, rng, peers)

    for i, basket in enumerate(baskets, 1):
        if i == 1 or i % 10 == 0 or i == len(baskets):
            say(f"Placebo {i} of {len(baskets)}")
        d = Draw(basket)
        try:
            d.stats = bt.run(fn, frames, basket, start, end, warmup, cost_bps).stats
        except Exception as e:
            d.error = f"{type(e).__name__}: {e}"
        result.draws.append(d)
    return result
