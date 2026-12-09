"""tests/test_wf_no_lookahead.py: the walk-forward strategy optimisation sees no future.

Reviewer 3 asked that parameters be optimised "exclusively within the
corresponding optimization window". These tests pin that the configuration held
in window k+1 is a function of window k's P&L only, that every indicator at
date t is a function of prices up to t only, that the stitched book holds the
selected configuration's positions, and that the objectives and bootstrap tests
behave on cases with known answers.

    python3 -m pytest tests/test_wf_no_lookahead.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest import run_wf_strategy_opt as wf  # noqa: E402


@pytest.fixture(scope="module")
def pnl():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2014-01-01", "2016-12-31")
    cols = [f"c{j}" for j in range(12)]
    return pd.DataFrame(rng.normal(0.0002, 0.01, (len(idx), 12)), index=idx, columns=cols)


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2012-01-01", "2014-12-31")
    r = pd.DataFrame(rng.normal(0.0003, 0.02, (len(idx), 15)), index=idx,
                     columns=[f"T{i}" for i in range(15)])
    r.iloc[:300, 3] = np.nan                                   # a late lister
    return wf.total_return_index(r)


@pytest.mark.parametrize("months", wf.WINDOWS_MONTHS)
@pytest.mark.parametrize("obj", wf.OBJECTIVES)
def test_selection_uses_only_the_previous_window(pnl, months, obj):
    sel = wf.select_configs(pnl, months, obj)
    wid = wf.window_ids(pnl.index, months)
    for k in list(sel.index)[::3]:
        noisy = pnl.copy()
        future = wid >= k                          # window k (the one traded) and later
        noisy.loc[future] = np.random.default_rng(k).normal(0, 0.05, (future.sum(), 12))
        assert wf.select_configs(noisy, months, obj)[k] == sel[k]


def test_selection_responds_to_the_previous_window(pnl):
    wid = wf.window_ids(pnl.index, 1)
    rigged = pnl.copy()
    rigged.loc[wid == 4, "c7"] += 0.05                         # c7 dominates window 4
    assert wf.select_configs(rigged, 1, "net_return")[5] == "c7"


def test_ties_go_to_the_first_configuration_in_grid_order():
    idx = pd.bdate_range("2014-01-01", "2014-03-31")
    flat = pd.DataFrame(0.0, index=idx, columns=["a", "b", "c"])
    assert set(wf.select_configs(flat, 1, "sharpe")) == {"a"}


@pytest.mark.parametrize("strategy,setting", [
    ("RSI", {"n": 14}), ("SMA", {"fast": 10, "slow": 50}), ("EMA", {"fast": 10, "slow": 50}),
    ("MACD", {"fast": 12, "slow": 26, "signal": 9}), ("Momentum", {"months": 12}),
    ("Reversal", {"days": 5}),
])
def test_indicators_are_causal(prices, strategy, setting):
    base = wf.indicator(strategy, prices, setting)
    cut = prices.index[500]
    shocked = prices.copy()
    shocked.loc[shocked.index > cut] *= 3.0                    # rewrite the future
    again = wf.indicator(strategy, shocked, setting)
    pd.testing.assert_frame_equal(base.loc[:cut], again.loc[:cut])


def test_indicators_respect_listing_dates(prices):
    sig = wf.indicator("SMA", prices, {"fast": 10, "slow": 50})
    first = prices["T3"].first_valid_index()
    assert sig.loc[:first, "T3"].isna().all()


def test_stitched_book_holds_the_selected_positions(pnl):
    idx = pnl.index
    positions = {c: pd.DataFrame(float(j), index=idx, columns=["x", "y"])
                 for j, c in enumerate(pnl.columns)}
    sel = wf.select_configs(pnl, 2, "sharpe")
    out = wf.stitch_positions(positions, sel, 2, idx)
    wid = wf.window_ids(idx, 2)
    for k, cfg in sel.items():
        assert (out.loc[wid == k, "x"] == float(list(pnl.columns).index(cfg))).all()
    assert (out.loc[wid == 0] == 0.0).all().all()              # nothing chosen yet: cash


def test_objectives_on_known_series():
    x = np.array([0.01, -0.02, 0.03, -0.01])
    assert wf.objective(x, "net_return") == pytest.approx(0.01)
    assert wf.objective(x, "win_rate") == pytest.approx(0.5)
    assert wf.objective(x, "max_dd") == pytest.approx(-0.02)
    assert wf.objective(np.zeros(5), "sharpe") == 0.0
    assert wf.objective(np.zeros(5), "max_dd") == 0.0


def test_windows_align_on_the_common_span():
    span = pd.bdate_range(wf.SPAN_START, wf.SPAN_END)
    for months, n in zip(wf.WINDOWS_MONTHS, (132, 66, 22)):
        wid = wf.window_ids(span, months)
        assert len(np.unique(wid)) == n
        first = pd.bdate_range(wf.BOOK_START, wf.SPAN_START)[:-1]
        assert wf.window_ids(first, months).max() < wid.min()  # no window straddles the start


def test_bootstrap_tests_on_known_cases():
    rng = np.random.default_rng(3)
    n = 1500
    base = rng.normal(0.0, 0.01, n)
    R = pd.DataFrame({"CAVAL": base, "same": base + rng.normal(0, 1e-4, n),
                      "better": base + 0.004})
    t = wf.sharpe_diff_tests(R, "CAVAL", 499, np.random.default_rng(4)).set_index("strategy")
    assert t.loc["same", "p_romano_wolf"] > 0.2
    assert t.loc["better", "p_romano_wolf"] < 0.01
    assert (t["p_romano_wolf"] >= t["p_boot"] - 1e-12).all()  # stepdown never below raw
    assert wf.spa_test(R, "CAVAL", 499, np.random.default_rng(5)) < 0.01
    worse = pd.DataFrame({"CAVAL": base + 0.004, "a": base, "b": base - 0.001})
    assert wf.spa_test(worse, "CAVAL", 499, np.random.default_rng(6)) > 0.5
