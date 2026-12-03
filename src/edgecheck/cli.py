"""edgecheck: is your backtest's edge in the rules, or in the names?

  edgecheck names NVDA AAPL MSFT --start 2023-01-01 --end 2025-12-31
  edgecheck rules my_strategy.py --tickers NVDA,AAPL,MSFT --start 2023-01-01
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

from . import __version__, backtest, data, placebo, report

STRATEGY_NAMES = ("weights", "signals", "generate_signals", "strategy")


def load_strategy(path: str):
    """Import a strategy file and return its function. The file runs on your
    machine, as your own code; edgecheck does not sandbox it."""
    p = Path(path)
    spec = importlib.util.spec_from_file_location(f"edgecheck_user_{p.stem}", p)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in STRATEGY_NAMES:
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    raise SystemExit(f"{path} defines none of: {', '.join(STRATEGY_NAMES)}")


def _tickers(values):
    out = []
    for v in values or []:
        out += [t for t in v.replace(",", " ").split() if t]
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="edgecheck", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"edgecheck {__version__}")
    sub = ap.add_subparsers(dest="mode", required=True)

    def common(p):
        p.add_argument("--start", required=True, help="first day of the backtest window (YYYY-MM-DD)")
        p.add_argument("--end", default=None, help="last day (default: today)")
        p.add_argument("--draws", type=int, default=50, help="placebo baskets (default 50)")
        p.add_argument("--matched", action="store_true",
                       help="draw peers matched on sector, volatility, return and dollar volume")
        p.add_argument("--neighbours", type=int, default=10, help="peers per name in --matched (default 10)")
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--cost-bps", type=float, default=5.0, help="cost per trade in basis points (default 5)")
        p.add_argument("--keep", default="", help="tickers never swapped out, e.g. SPY,TLT")
        p.add_argument("--members", help="CSV of the index on the start date (ticker[,sector]) instead of Wikipedia")
        p.add_argument("--prices-dir", help="folder of <TICKER>.csv price files instead of Yahoo Finance")
        p.add_argument("--json", action="store_true", help="print the result as JSON")
        p.add_argument("--quiet", action="store_true", help="no progress lines")

    n = sub.add_parser("names", help="are your names unusual? (no code needed)")
    n.add_argument("tickers", nargs="+")
    common(n)

    r = sub.add_parser("rules", help="does your strategy's code still work on other names?")
    r.add_argument("strategy", help="Python file defining weights(prices) or generate_signals(prices)")
    r.add_argument("--tickers", required=True, action="append")
    r.add_argument("--warmup", type=int, default=252, help="sessions of history before --start (default 252)")
    r.add_argument("--no-lookahead-check", action="store_true")
    common(r)
    return ap


def main(argv=None, *, prices: data.PriceSource | None = None, universe: data.Universe | None = None) -> int:
    args = parser().parse_args(argv)
    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.today().normalize()
    say = (lambda m: None) if args.quiet or args.json else (lambda m: print(m, file=sys.stderr))

    if universe is None:
        if args.members:
            universe = data.universe_from_csv(args.members, start)
        else:
            say("Rebuilding the S&P 500 on the start date from Wikipedia")
            universe = data.sp500_on(start)
    if prices is None:
        prices = data.CsvPrices(args.prices_dir) if args.prices_dir else data.YahooPrices()

    if args.mode == "names":
        fn, tickers, warmup, lookahead = backtest.equal_weight, _tickers(args.tickers), 0, False
    else:
        fn, tickers, warmup = load_strategy(args.strategy), _tickers(args.tickers), args.warmup
        lookahead = not args.no_lookahead_check

    result = placebo.check(
        fn, tickers, start, end, universe, prices, mode=args.mode,
        arm="matched" if args.matched else "uniform", draws=args.draws, neighbours=args.neighbours,
        seed=args.seed, cost_bps=args.cost_bps, warmup=warmup, keep=_tickers([args.keep]),
        lookahead=lookahead, progress=say)
    print(report.as_json(result) if args.json else report.text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
