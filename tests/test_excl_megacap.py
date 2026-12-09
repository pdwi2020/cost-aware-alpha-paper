"""src/backtest/run_excl_megacap.py: mega-caps ranked on eligible stock-days only."""

import pandas as pd

from src.backtest.run_excl_megacap import identify_megacap_tickers


def test_ineligible_names_and_days_do_not_rank():
    dates = pd.bdate_range("2015-01-01", periods=3)
    rows = []
    for d in dates:
        rows += [("SPY", d, 100.0, 1e8), ("AAPL", d, 10.0, 1e6), ("XYZ", d, 1.0, 1e5)]
    # A stock with huge volume, but only on a day it was not eligible.
    rows.append(("IPO", dates[0], 50.0, 1e9))
    ohlcv = pd.DataFrame(rows, columns=["ticker", "date", "close", "volume"])
    eligible = pd.MultiIndex.from_tuples(
        [(t, d) for d in dates for t in ("AAPL", "XYZ")], names=["ticker", "date"])
    top, avg = identify_megacap_tickers(ohlcv, eligible, n=1)
    assert top == ["AAPL"]
    assert set(avg.index) == {"AAPL", "XYZ"}
