"""Turn a Result into a short text report or JSON."""

from __future__ import annotations

import json
from dataclasses import asdict

from .placebo import KEEP_SHARE, Result


def _f(x, fmt="{:.2f}"):
    return "n/a" if x is None else fmt.format(x)


def _pct(x):
    return _f(x, "{:.1%}")


def text(r: Result) -> str:
    verdict, reason = r.verdict
    test = "names test" if r.mode == "names" else "rules test"
    lines = [
        f"edgecheck: {test}, {r.arm} placebo, {len(r.draws)} draws, seed {r.seed}",
        f"Window {r.start.date()} to {r.end.date()}, costs {r.cost_bps:g} bps per trade",
        "",
        f"Your names ({len(r.own_tickers)}): {' '.join(r.own_tickers)}",
    ]
    if r.own:
        lines.append(f"  Sharpe {_f(r.own.sharpe)}   annual return {_pct(r.own.annual_return)}   "
                     f"max drawdown {_pct(r.own.max_drawdown)}   {r.own.sessions} sessions")
    else:
        lines.append(f"  {r.own_error}")
    if r.kept:
        lines.append(f"  Kept in every basket: {' '.join(r.kept)}")
    rule = "the same equal-weight holding" if r.mode == "names" else "the same code"
    pool = "matched peers" if r.arm == "matched" else "random members"
    lines += [
        "",
        f"{rule.capitalize()} on {pool} of the S&P 500 on {r.start.date()} "
        f"(pool of {r.pool_size} names):",
        f"  median Sharpe {_f(r.median)}   10th to 90th percentile {_f(r.percentile(10))} to {_f(r.percentile(90))}",
    ]
    measured = len(r.placebo_sharpes)
    if r.at_or_above is not None:
        lines.append(f"  placebo runs at or above yours: {r.at_or_above} of {measured}")
    if measured < len(r.draws):
        lines.append(f"  runs that could not be measured: {len(r.draws) - measured}")
    if r.kept_share is not None:
        lines.append(f"  Sharpe kept on other names: {r.kept_share:.0%} (holds at {KEEP_SHARE:.0%} or more)")
    lines += ["", f"VERDICT: {verdict}. {reason[0].upper() + reason[1:]}."]

    if r.lookahead_cuts:
        lines += ["", f"WARNING: the strategy's weights before {', '.join(r.lookahead_cuts)} changed when "
                      "later data was removed. It is using information from the future, so its own "
                      "result cannot be trusted either way."]
    notes = list(r.notes)
    if r.arm == "matched" and r.matched_fallbacks:
        notes.append(f"{r.matched_fallbacks} matched slots had no peer and were drawn uniformly.")
    if r.mode == "names":
        notes.append("The names test holds each name equally and never trades. It asks only how "
                     "unusual the names are, not whether any rule works.")
    if notes:
        lines += ["", "Notes:"] + [f"  - {n}" for n in notes]
    return "\n".join(lines)


def as_json(r: Result) -> str:
    verdict, reason = r.verdict
    d = {
        "verdict": verdict, "reason": reason,
        "mode": r.mode, "arm": r.arm, "seed": r.seed, "cost_bps": r.cost_bps,
        "start": str(r.start.date()), "end": str(r.end.date()),
        "own_tickers": r.own_tickers, "kept": r.kept, "replaced": r.replaced,
        "own": asdict(r.own) if r.own else None, "own_error": r.own_error,
        "placebo": {
            "draws": len(r.draws), "measured": len(r.placebo_sharpes),
            "median_sharpe": r.median, "p10": r.percentile(10), "p90": r.percentile(90),
            "at_or_above_own": r.at_or_above, "kept_share": r.kept_share,
            "keep_share_required": KEEP_SHARE,
            "runs": [{"tickers": d.tickers, "sharpe": d.sharpe, "error": d.error} for d in r.draws],
        },
        "pool_size": r.pool_size, "members_on_start": r.members_on_start,
        "members_without_data": r.members_without_data, "universe_source": r.universe_source,
        "matched_fallbacks": r.matched_fallbacks, "lookahead_cuts": r.lookahead_cuts,
        "notes": r.notes,
    }
    return json.dumps(d, indent=2)
