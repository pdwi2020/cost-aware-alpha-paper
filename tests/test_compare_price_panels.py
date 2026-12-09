"""The panel diff guard of scripts/rebuild_price_panel.sh."""

import pandas as pd

from tools.compare_price_panels import changed_tickers, main


def _panel(rows):
    df = pd.DataFrame(rows, columns=["ticker", "date", "close", "volume", "source"])
    df["date"] = pd.to_datetime(df["date"])
    return df


OLD = _panel([("A", "2020-01-02", 10.0, 100, "yfinance"),
              ("B", "2020-01-02", 20.0, 100, "yfinance"),
              ("C", "2020-01-02", 30.0, 100, "yfinance")])


def test_unchanged_panels_report_nothing():
    assert changed_tickers(OLD, OLD.copy()).empty


def test_added_removed_and_changed_rows_are_counted_per_ticker():
    new = _panel([("A", "2020-01-02", 10.0, 100, "yfinance"),
                  ("B", "2020-01-02", 21.0, 100, "yfinance"),
                  ("D", "2020-01-02", 40.0, 100, "finnhub_1m_session")])
    s = changed_tickers(OLD, new).set_index("ticker")
    assert sorted(s.index) == ["B", "C", "D"]
    assert s.loc["B", "changed"] == 1
    assert s.loc["C", "only_old"] == 1
    assert s.loc["D", "only_new"] == 1


def test_guard_fails_on_an_unexpected_ticker(tmp_path):
    new = OLD.copy()
    new.loc[new["ticker"] == "C", "source"] = "finnhub_1m_session"
    old_p, new_p = tmp_path / "old.parquet", tmp_path / "new.parquet"
    OLD.to_parquet(old_p)
    new.to_parquet(new_p)
    assert main([str(old_p), str(new_p), "--allowed", "C"]) == 0
    assert main([str(old_p), str(new_p), "--allowed", "B"]) == 1
