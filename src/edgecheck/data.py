"""Where the data comes from: the S&P 500 as it stood on a date, and prices.

Everything here is free and is fetched on the user's own machine. Nothing is
sent anywhere except the requests to Wikipedia and Yahoo Finance that fetch
the data, and both are cached under ~/.cache/edgecheck.

Two limits are reported with every result, not hidden:
  - The index history is rebuilt from Wikipedia's "Historical components of the
    S&P 500" page, which anyone can edit and which records the ticker a company
    had on the day it left. A company that changed ticker and later left may
    not be found on Yahoo.
  - Yahoo carries little or nothing for most companies that no longer trade, so
    the pool of names a placebo draws from is mostly survivors.
"""

from __future__ import annotations

import contextlib
import io
import os
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

USER_AGENT = "edgecheck/0.1 (open-source backtest checker)"
CONSTITUENTS_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CHANGES_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"
FIELDS = ("Open", "High", "Low", "Close", "Volume")


def cache_dir() -> Path:
    return Path(os.environ.get("EDGECHECK_CACHE", Path.home() / ".cache" / "edgecheck"))


def yahoo_symbol(ticker: str) -> str:
    """BRK.B -> BRK-B, the form Yahoo uses."""
    return str(ticker).strip().upper().replace(".", "-")


# --------------------------------------------------------------------------
# The index on a date
# --------------------------------------------------------------------------

@dataclass
class Universe:
    """The S&P 500 on one date, as far as the source can tell."""
    date: pd.Timestamp
    members: list[str]
    sectors: dict[str, str] = field(default_factory=dict)  # today's GICS sector, where known
    source: str = ""


def members_on(date, current: set[str], changes: pd.DataFrame) -> set[str]:
    """Walk the index back from today's members to `date`.

    `changes` has columns date, added, removed (a blank side is NaN). A change
    dated on `date` itself has already happened; every later change is undone,
    newest first.
    """
    date = pd.Timestamp(date)
    members = set(current)
    later = changes[changes["date"] > date].sort_values("date", ascending=False, kind="stable")
    for added, removed in zip(later["added"], later["removed"]):
        if isinstance(added, str) and added:
            members.discard(added)
        if isinstance(removed, str) and removed:
            members.add(removed)
    return members


def parse_constituents(table: pd.DataFrame) -> dict[str, str]:
    """Wikipedia's constituents table -> {ticker: GICS sector}."""
    return {yahoo_symbol(t): str(s) for t, s in zip(table["Symbol"], table["GICS Sector"])}


def parse_changes(table: pd.DataFrame) -> pd.DataFrame:
    """Wikipedia's historical-components table -> columns date, added, removed."""
    flat = table.copy()
    if isinstance(flat.columns, pd.MultiIndex):
        flat.columns = [" ".join(str(p) for p in col if p) for col in flat.columns]

    def col(*words):
        for c in flat.columns:
            if all(w.lower() in c.lower() for w in words):
                return flat[c]
        raise ValueError(f"no column with {words} in {list(flat.columns)}")

    def tick(series):
        return series.map(lambda v: yahoo_symbol(v) if isinstance(v, str) and v.strip() else np.nan)

    out = pd.DataFrame({
        "date": pd.to_datetime(col("date"), errors="coerce", format="mixed"),
        "added": tick(col("added", "ticker")),
        "removed": tick(col("removed", "ticker")),
    })
    return out.dropna(subset=["date"]).reset_index(drop=True)


def _get(url: str) -> str:
    import requests
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    r.raise_for_status()
    return r.text


def wikipedia_index(max_age_days: float = 7) -> tuple[dict[str, str], pd.DataFrame]:
    """Today's members with sectors, and the change history; cached."""
    path = cache_dir() / "sp500_wikipedia.pkl"
    if path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400:
        try:
            with path.open("rb") as f:
                return pickle.load(f)
        except Exception:
            # A cache written under another pandas version may not load:
            # fetch it again rather than fail.
            pass
    cons = pd.read_html(io.StringIO(_get(CONSTITUENTS_URL)), attrs={"id": "constituents"})[0]
    tables = pd.read_html(io.StringIO(_get(CHANGES_URL)))
    changes = next(t for t in tables if isinstance(t.columns, pd.MultiIndex)
                   and any("Added" in str(c[0]) for c in t.columns))
    result = (parse_constituents(cons), parse_changes(changes))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(result, f)
    return result


def sp500_on(date) -> Universe:
    sectors, changes = wikipedia_index()
    members = members_on(date, set(sectors), changes)
    return Universe(pd.Timestamp(date), sorted(members),
                    {t: s for t, s in sectors.items() if t in members},
                    "Wikipedia: List of S&P 500 companies + Historical components of the S&P 500")


def universe_from_csv(path, date) -> Universe:
    """Your own list of the index on the start date: a CSV with a `ticker`
    column and, optionally, a `sector` column."""
    df = pd.read_csv(path)
    tickers = [yahoo_symbol(t) for t in df["ticker"]]
    sectors = {}
    if "sector" in df.columns:
        sectors = {yahoo_symbol(t): str(s) for t, s in zip(df["ticker"], df["sector"]) if isinstance(s, str)}
    return Universe(pd.Timestamp(date), sorted(set(tickers)), sectors, f"file: {path}")


# --------------------------------------------------------------------------
# Prices
# --------------------------------------------------------------------------

class PriceSource:
    """Gives daily OHLCV frames (index: date; columns: FIELDS), split- and
    dividend-adjusted. An empty frame means the source has nothing."""

    def get(self, tickers: list[str]) -> dict[str, pd.DataFrame]:  # pragma: no cover
        raise NotImplementedError

    def kind(self, ticker: str) -> str | None:
        """'ETF', 'EQUITY', ... where the source knows; None otherwise."""
        return None


class YahooPrices(PriceSource):
    """Yahoo Finance through yfinance, cached one file per ticker."""

    def __init__(self, max_age_days: float = 1, chunk: int = 100):
        self.dir = cache_dir() / "prices"
        self.max_age = max_age_days * 86400
        self.chunk = chunk

    def _path(self, t):
        return self.dir / f"{t}.pkl"

    def _fresh(self, t):
        p = self._path(t)
        return p.exists() and time.time() - p.stat().st_mtime < self.max_age

    def get(self, tickers):
        import logging
        import yfinance as yf
        logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # names with no data are reported, not printed
        tickers = [yahoo_symbol(t) for t in tickers]
        stale = [t for t in dict.fromkeys(tickers) if not self._fresh(t)]
        self.dir.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(stale), self.chunk):
            batch = stale[i:i + self.chunk]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                raw = yf.download(batch, period="max", auto_adjust=True, group_by="ticker",
                                  threads=True, progress=False)
            for t in batch:
                frame = pd.DataFrame(columns=list(FIELDS), dtype=float)
                try:
                    sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                    sub = sub[list(FIELDS)].dropna(subset=["Close"])
                    if len(sub):
                        frame = sub.astype(float)
                        frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
                except (KeyError, ValueError):
                    pass
                with self._path(t).open("wb") as f:
                    pickle.dump(frame, f)
        out = {}
        for t in tickers:
            with self._path(t).open("rb") as f:
                out[t] = pickle.load(f)
        return out

    def kind(self, ticker):
        path = cache_dir() / "kinds" / f"{yahoo_symbol(ticker)}.txt"
        if path.exists():
            return path.read_text() or None
        try:
            import yfinance as yf
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                kind = (yf.Ticker(yahoo_symbol(ticker)).info or {}).get("quoteType") or ""
        except Exception:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(kind)
        return kind or None


class CsvPrices(PriceSource):
    """Your own prices: one <TICKER>.csv per name with a Date column and
    Open, High, Low, Close, Volume (adjusted)."""

    def __init__(self, directory):
        self.dir = Path(directory)

    def get(self, tickers):
        out = {}
        for t in tickers:
            t = yahoo_symbol(t)
            p = self.dir / f"{t}.csv"
            if not p.exists():
                out[t] = pd.DataFrame(columns=list(FIELDS), dtype=float)
                continue
            df = pd.read_csv(p, parse_dates=["Date"], index_col="Date")
            out[t] = df[list(FIELDS)].astype(float).dropna(subset=["Close"])
        return out


class MemoryPrices(PriceSource):
    """Prices already in memory (tests, notebooks)."""

    def __init__(self, frames: dict[str, pd.DataFrame], kinds: dict[str, str] | None = None):
        self.frames = {yahoo_symbol(k): v for k, v in frames.items()}
        self.kinds = kinds or {}

    def get(self, tickers):
        empty = pd.DataFrame(columns=list(FIELDS), dtype=float)
        return {yahoo_symbol(t): self.frames.get(yahoo_symbol(t), empty) for t in tickers}

    def kind(self, ticker):
        return self.kinds.get(yahoo_symbol(ticker))


def panel(frames: dict[str, pd.DataFrame], field: str, tickers: list[str]) -> pd.DataFrame:
    """One field for many tickers, aligned on the union of their dates."""
    cols = {t: frames[t][field] for t in tickers if t in frames and len(frames[t])}
    df = pd.DataFrame(cols).sort_index()
    return df.reindex(columns=tickers)
