"""Tests for the price-panel provenance recorder."""

import numpy as np
import pandas as pd
import pytest

from src.data.record_price_panel import (
    MINUTE_SOURCE, annual_snapshot_facts, coverage_facts, cross_source_summary,
    on_member_days, paired_returns, source_counts, ticker_year_agreement)


def _bars(ticker, closes, start="2018-01-02"):
    dates = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame({"ticker": ticker, "date": dates, "close": closes})


def _walk(seed, n, start="2018-01-02", ticker="X"):
    rng = np.random.default_rng(seed)
    return _bars(ticker, 100 * np.cumprod(1 + rng.normal(0, 0.01, n)), start)


def test_source_counts_shares_and_tickers():
    panel = pd.DataFrame({
        "ticker": ["A", "A", "B", "C"],
        "source": ["yfinance", "yfinance", MINUTE_SOURCE, MINUTE_SOURCE],
    })
    facts = source_counts(panel)
    assert facts["n_stock_days"] == 4
    assert facts["n_stock_days_minute"] == 2
    assert facts["n_stock_days_yfinance"] == 2
    assert facts["minute_share_pct"] == pytest.approx(50.0)
    assert facts["n_tickers_minute"] == 2


def test_coverage_facts_reads_daily_membership_column():
    cov = pd.DataFrame({"year": [2010, 2024], "new_coverage_pct": [91.319, 99.588],
                        "old_coverage_pct": [83.8, 98.7]})
    assert coverage_facts(cov, 2010, 2024) == {"coverage_2010_pct": 91.319,
                                               "coverage_2024_pct": 99.588}


def test_on_member_days_drops_non_member_rows():
    bars = _bars("X", np.linspace(100, 110, 10))
    members = bars[["ticker", "date"]].iloc[2:5]
    assert len(on_member_days(bars, members)) == 3


def test_gap_in_one_source_does_not_create_a_multi_day_return():
    primary = _walk(1, 300)
    minute = primary.drop(index=[100]).reset_index(drop=True)
    pairs = paired_returns(minute, primary)
    # Day 100 is missing from one source: the returns into and out of it are
    # dropped, not replaced by a two-day return compared with a one-day one.
    assert len(pairs) == 297
    assert np.allclose(pairs["ret_minute"], pairs["ret_primary"])


def test_returns_across_a_long_gap_are_excluded():
    # The return across a multi-year gap must not be compared: one source may
    # be split-adjusted across the gap and the other not.
    primary = pd.concat([_walk(2, 250, "2010-01-04"), _walk(3, 250, "2014-01-02")],
                        ignore_index=True)
    minute = primary.copy()
    minute.loc[minute["date"].dt.year == 2014, "close"] *= 4.0   # unadjusted split
    pairs = paired_returns(minute, primary)
    assert len(pairs) == 498
    assert np.allclose(pairs["ret_minute"], pairs["ret_primary"])


def test_classes_agree_outlier_identity_short():
    same = _walk(4, 260, ticker="A")
    split = _walk(5, 260, ticker="B")
    split_minute = split.copy()
    split_minute.loc[130:, "close"] /= 2.0            # a 2-for-1 split left unadjusted
    other = _walk(6, 260, ticker="C")                 # a different company
    other_minute = _walk(7, 260, ticker="C")
    short = _walk(8, 20, ticker="D")
    minute = pd.concat([same, split_minute, other_minute, short], ignore_index=True)
    primary = pd.concat([same, split, other, short], ignore_index=True)
    table = ticker_year_agreement(paired_returns(minute, primary)).set_index("ticker")
    assert table.loc["A", "class"] == "agree"
    assert table.loc["B", "class"] == "outlier_days"
    assert table.loc["B", "n_outlier_days"] == 1
    assert table.loc["C", "class"] == "identity"
    assert table.loc["D", "class"] == "short"


def test_noisy_close_prints_are_not_an_identity_mismatch():
    # On a low-priced, volatile name the two sources' closing prints differ by
    # the bid-ask bounce, which breaks the 50 bp rule on many days while the
    # returns still correlate: the class must not be "identity".
    rng = np.random.default_rng(9)
    closes = 5.0 * np.cumprod(1 + rng.normal(0, 0.02, 260))
    primary = _bars("T", closes)
    minute = _bars("T", closes * (1 + rng.normal(0, 0.003, 260)))
    table = ticker_year_agreement(paired_returns(minute, primary))
    assert table["share_agree"].iloc[0] < 0.8
    assert table["class"].iloc[0] != "identity"


def test_summary_counts_identity_member_days():
    table = pd.DataFrame({
        "ticker": ["A", "B", "C", "D"], "year": [2010, 2010, 2010, 2010],
        "n_days": [250, 250, 250, 10], "return_correlation": [0.999, 0.6, 0.2, 0.9],
        "share_agree": [0.99, 0.95, 0.2, 0.5], "n_outlier_days": [0, 1, 30, 0],
        "class": ["agree", "outlier_days", "identity", "short"],
    })
    days = pd.Series([252, 252, 252, 12],
                     index=pd.MultiIndex.from_tuples(
                         [("A", 2010), ("B", 2010), ("C", 2010), ("D", 2010)],
                         names=["ticker", "year"]))
    s = cross_source_summary(table, days)
    assert s["n_ticker_years"] == 3
    assert s["n_identity_tickers"] == 1
    assert s["identity_member_days"] == 252
    assert s["identity_member_days_pct"] == pytest.approx(100 * 252 / 768)
    assert s["n_outlier_ticker_years"] == 1


def test_annual_snapshot_facts_first_last_worst_year_and_lookahead():
    avd = pd.DataFrame({"year": [2010, 2011, 2025], "jaccard": [0.6, 0.55, 0.93]})
    lookahead = {"firms_not_members": ["APP", "COIN"], "renamed_members": {"FISV": "FI"}}
    assert annual_snapshot_facts(avd, lookahead) == {
        "jaccard_2010": 0.6, "jaccard_2025": 0.93, "jaccard_min": 0.55,
        "lookahead_2025_n_firms": 2, "lookahead_2025_n_renamed": 1}
