import json
import math

import numpy as np
import pandas as pd
import pytest

from edgecheck import backtest as bt
from edgecheck import cli, data, placebo, report

DATES = pd.bdate_range("2019-01-01", "2024-12-31")
START, END = pd.Timestamp("2021-01-04"), pd.Timestamp("2024-12-31")


def frame(open_returns, dates=DATES, volume=1e6):
    o = 100 * np.cumprod(1 + np.asarray(open_returns))
    return pd.DataFrame({"Open": o, "High": o * 1.01, "Low": o * 0.99, "Close": o * 1.001,
                         "Volume": volume}, index=dates)


def market(n_pool=60, winners=("WIN1", "WIN2", "WIN3"), wednesday_bonus=0.0, seed=0):
    """A flat pool of noise, plus a few names with strong drift."""
    rng = np.random.default_rng(seed)
    wed = (DATES.day_of_week == 2).astype(float) * wednesday_bonus
    frames = {}
    for i in range(n_pool):
        frames[f"P{i:02d}"] = frame(rng.normal(0, 0.01, len(DATES)) + wed)
    for w in winners:
        frames[w] = frame(rng.normal(0.003, 0.01, len(DATES)) + wed)
    members = sorted(frames)
    sectors = {t: ("Tech" if i % 2 else "Energy") for i, t in enumerate(members)}
    return data.MemoryPrices(frames), data.Universe(START, members, sectors, "test")


# ---- the index on a date ---------------------------------------------------

def test_members_on_walks_changes_back():
    changes = pd.DataFrame({
        "date": pd.to_datetime(["2024-06-01", "2023-01-02", "2020-01-01"]),
        "added": ["NEW", "MID", "OLD"],
        "removed": ["GONE", np.nan, "ANC"],
    })
    today = {"NEW", "MID", "OLD", "KEEP"}
    assert data.members_on("2024-06-01", today, changes) == today          # same-day change already happened
    assert data.members_on("2024-05-31", today, changes) == {"GONE", "MID", "OLD", "KEEP"}
    assert data.members_on("2022-12-30", today, changes) == {"GONE", "OLD", "KEEP"}


def test_parse_changes_multiindex():
    cols = pd.MultiIndex.from_tuples([("Effective Date", "Effective Date"), ("Added", "Ticker"),
                                      ("Added", "Security"), ("Removed", "Ticker"),
                                      ("Removed", "Security"), ("Reason", "Reason")])
    t = pd.DataFrame([["October 30, 2026", "OKTA", "Okta", "KVUE", "Kenvue", "x"],
                      ["October 6, 2026", np.nan, np.nan, "BRK.B", "Berkshire", "y"],
                      ["not a date", "A", "A", "B", "B", "z"]], columns=cols)
    out = data.parse_changes(t)
    assert list(out["added"].fillna("")) == ["OKTA", ""]
    assert list(out["removed"]) == ["KVUE", "BRK-B"]


# ---- the backtest ----------------------------------------------------------

def test_booleans_become_equal_weights_and_never_lever():
    idx = pd.RangeIndex(2)
    w = bt.to_weights(pd.DataFrame({"A": [True, True], "B": [True, False]}), idx, ["A", "B"])
    assert w.loc[0].tolist() == [0.5, 0.5] and w.loc[1].tolist() == [1.0, 0.0]
    w = bt.to_weights(pd.DataFrame({"A": [0.3], "B": [0.2]}), pd.RangeIndex(1), ["A", "B"])
    assert w.loc[0].tolist() == [0.3, 0.2]                                   # cash allowed
    w = bt.to_weights(pd.DataFrame({"A": [2.0], "B": [-2.0]}), pd.RangeIndex(1), ["A", "B"])
    assert w.loc[0].abs().sum() == pytest.approx(1.0)


def test_entries_exits_hold_between():
    idx = pd.RangeIndex(5)
    e = pd.DataFrame({"A": [False, True, False, False, False]})
    x = pd.DataFrame({"A": [False, False, False, True, False]})
    assert bt.to_weights((e, x), idx, ["A"])["A"].tolist() == [0, 1, 1, 0, 0]


def test_weight_decided_at_t_earns_the_open_to_open_return_two_rows_later():
    dates = pd.bdate_range("2024-01-01", periods=40)
    r = np.zeros(40)
    r[22] = 0.10                                     # open of row 22 is 10% above row 21
    frames = {"A": frame(r, dates)}

    def hold_day_20(prices):
        w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        w.iloc[20] = 1.0
        return w

    out = bt.run(hold_day_20, frames, ["A"], dates[0], dates[-1], warmup=0, cost_bps=0)
    assert out.returns.iloc[22] == pytest.approx(0.10)
    assert out.returns.drop(out.returns.index[22]).abs().max() == 0


def test_costs_are_charged_on_what_is_traded():
    dates = pd.bdate_range("2024-01-01", periods=40)
    frames = {"A": frame(np.zeros(40), dates)}
    out = bt.run(lambda p: p.notna(), frames, ["A"], dates[0], dates[-1], warmup=0, cost_bps=10)
    assert out.returns.sum() == pytest.approx(-0.001)                       # one entry, 10 bps


def test_sharpe_is_none_not_zero_when_unmeasurable():
    s = bt.stats(pd.Series([0.0] * 50), pd.Series([0.0] * 50))
    assert s.sharpe is None
    assert bt.stats(pd.Series([0.01] * 5), pd.Series([1.0] * 5)).sharpe is None


def test_lookahead_is_caught_and_an_honest_rule_passes():
    prices, uni = market()
    frames = prices.get(["WIN1", "WIN2"])
    peek = lambda p: p.shift(-1) > p                                         # noqa: E731
    honest = lambda p: p > p.rolling(20).mean()                              # noqa: E731
    assert bt.lookahead_check(peek, frames, ["WIN1", "WIN2"], START, END)
    assert bt.lookahead_check(honest, frames, ["WIN1", "WIN2"], START, END) == []


# ---- the placebo -----------------------------------------------------------

def test_uniform_draws_are_same_size_never_own_and_reproducible():
    own = ["A", "B", "SPY"]
    pool = ["A", "B"] + [f"P{i}" for i in range(20)]
    b1, _ = placebo.draw_baskets(own, ["A", "B"], pool, 30, np.random.default_rng(7))
    b2, _ = placebo.draw_baskets(own, ["A", "B"], pool, 30, np.random.default_rng(7))
    assert b1 == b2
    for b in b1:
        assert len(b) == 3 and b[2] == "SPY" and not {"A", "B"} & set(b) and len(set(b)) == 3


def test_matched_peers_prefer_same_sector_and_nearest():
    feats = pd.DataFrame({"vol": [0.2, 0.21, 0.5, 0.2], "ret": [0.1, 0.1, 0.9, 0.1],
                          "logdv": [15, 15, 18, 15]}, index=["OWN", "NEAR", "FAR", "OTHERSEC"])
    sectors = {"OWN": "Tech", "NEAR": "Tech", "FAR": "Tech", "OTHERSEC": "Energy"}
    peers = placebo.matched_peers(["OWN"], ["NEAR", "FAR", "OTHERSEC"], feats, sectors, neighbours=1)
    assert peers["OWN"] == ["NEAR"]
    peers = placebo.matched_peers(["OWN"], ["NEAR", "FAR", "OTHERSEC"], feats, sectors, neighbours=3)
    assert peers["OWN"][-1] == "FAR"                                         # too few in sector: all sectors


def test_names_test_fails_when_the_edge_is_the_names():
    prices, uni = market()
    r = placebo.check(bt.equal_weight, ["WIN1", "WIN2", "WIN3"], START, END, uni, prices,
                      mode="names", draws=20, warmup=0)
    assert r.own.sharpe > 2
    assert r.verdict[0] == "FAILS"
    assert r.at_or_above == 0
    assert r.pool_size == 60


def test_rules_test_holds_when_the_rule_carries_it():
    prices, uni = market(wednesday_bonus=0.01)

    def monday_close(prices):                   # entered Tuesday open, earns Tuesday->Wednesday
        on = pd.Series(prices.index.day_of_week == 0, index=prices.index)
        return pd.DataFrame({c: on for c in prices.columns})

    for arm in ("uniform", "matched"):
        r = placebo.check(monday_close, ["WIN1", "WIN2", "WIN3"], START, END, uni, prices,
                          mode="rules", arm=arm, draws=15)
        assert r.verdict[0] == "HOLDS", (arm, r.verdict)
        assert r.lookahead_cuts == []


def test_failing_strategy_is_unmeasured_not_failed():
    prices, uni = market()

    def broken(prices):
        raise RuntimeError("boom")

    r = placebo.check(broken, ["WIN1"], START, END, uni, prices, draws=5)
    assert r.verdict[0] == "UNMEASURED"


def test_funds_are_kept_and_non_members_replaced():
    prices, uni = market()
    prices.frames["SPY"] = prices.frames["P00"]
    prices.frames["SMALL"] = prices.frames["P01"]
    prices.kinds = {"SPY": "ETF", "SMALL": "EQUITY"}
    r = placebo.check(bt.equal_weight, ["WIN1", "SPY", "SMALL"], START, END, uni, prices,
                      mode="names", draws=5, warmup=0)
    assert r.kept == ["SPY"] and r.replaced == ["WIN1", "SMALL"]
    assert all(d.tickers[1] == "SPY" for d in r.draws)


def test_pool_excludes_names_without_full_history():
    prices, uni = market()
    prices.frames["P00"] = prices.frames["P00"].iloc[:300]                  # stopped trading in 2020
    uni.members = uni.members + ["NODATA"]
    r = placebo.check(bt.equal_weight, ["WIN1"], START, END, uni, prices, mode="names", draws=5, warmup=0)
    assert "P00" in r.members_without_data and "NODATA" in r.members_without_data
    assert r.pool_size == 59 + 2                                            # 59 flat + WIN2, WIN3
    assert any("survivors" in n for n in r.notes)


# ---- the command line ------------------------------------------------------

def test_cli_names_and_rules(tmp_path, capsys):
    prices, uni = market()
    assert cli.main(["names", "WIN1", "WIN2", "--start", "2021-01-04", "--end", "2024-12-31",
                     "--draws", "10", "--quiet"], prices=prices, universe=uni) == 0
    out = capsys.readouterr().out
    assert "VERDICT: FAILS" in out and "names test" in out

    strat = tmp_path / "s.py"
    strat.write_text("def weights(prices):\n    return prices > prices.rolling(20).mean()\n")
    assert cli.main(["rules", str(strat), "--tickers", "WIN1,WIN2", "--start", "2021-01-04",
                     "--end", "2024-12-31", "--draws", "10", "--json"], prices=prices, universe=uni) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["verdict"] in {"HOLDS", "FAILS"} and d["placebo"]["draws"] == 10
    assert d["lookahead_cuts"] == []


def test_report_warns_on_lookahead():
    prices, uni = market()
    r = placebo.check(lambda p: p.shift(-1) > p, ["WIN1", "WIN2"], START, END, uni, prices, draws=5)
    assert "using information from the future" in report.text(r)


@pytest.mark.network
def test_wikipedia_rebuild_is_about_500_names():
    u = data.sp500_on("2020-01-02")
    assert 480 <= len(u.members) <= 520
    assert "AAPL" in u.members and "PLTR" not in u.members
