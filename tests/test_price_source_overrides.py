"""Price-source overrides: derived from the cross-source check, applied at assembly."""

import pandas as pd
import pytest

from src.data.build_daily_pit import drop_yfinance_ranges, load_price_source_overrides
from src.data.record_price_panel import (
    OVERRIDE_COLUMNS, merge_overrides, override_facts, source_overrides)


def _table(rows):
    return pd.DataFrame(rows, columns=["ticker", "year", "n_days", "return_correlation",
                                       "share_agree", "n_outlier_days", "class"])


def test_ticker_wrong_every_year_takes_the_minute_store():
    t = _table([("BBT", 2010, 250, 0.5, 0.3, 5, "identity"),
                ("BBT", 2011, 250, 0.6, 0.4, 5, "identity")])
    out = source_overrides(t, first_year=2010)
    assert out[["ticker", "action", "n_years"]].values.tolist() == [["BBT", "minute_store", 2]]


def test_ticker_wrong_before_a_merger_loses_those_years_back_to_the_panel_start():
    t = _table([("JCI", 2010, 250, 0.5, 0.3, 5, "identity"),
                ("JCI", 2011, 250, 0.6, 0.4, 5, "identity"),
                ("JCI", 2012, 250, 0.999, 0.99, 0, "agree")])
    out = source_overrides(t, first_year=2010)
    assert out[["action", "start", "end", "n_years"]].values.tolist() == [
        ["drop", "1900-01-01", "2011-12-31", 2]]


def test_mid_sample_runs_start_on_their_own_year_and_split_when_not_contiguous():
    t = _table([("IR", 2016, 250, 0.999, 0.99, 0, "agree"),
                ("IR", 2017, 250, 0.4, 0.3, 5, "identity"),
                ("IR", 2018, 250, 0.999, 0.99, 0, "agree"),
                ("IR", 2019, 250, 0.4, 0.3, 5, "identity")])
    out = source_overrides(t, first_year=2010)
    assert out[["start", "end"]].values.tolist() == [
        ["2017-01-01", "2017-12-31"], ["2019-01-01", "2019-12-31"]]


def test_short_years_and_agreeing_tickers_produce_no_override():
    t = _table([("A", 2010, 250, 0.999, 0.99, 0, "agree"),
                ("B", 2010, 10, 0.1, 0.1, 0, "short")])
    assert source_overrides(t, first_year=2010).empty


def test_merge_keeps_existing_rows_when_the_new_check_finds_nothing():
    existing = pd.DataFrame([["BBT", "minute_store", "", "", 10, "e"]], columns=OVERRIDE_COLUMNS)
    merged = merge_overrides(existing, pd.DataFrame(columns=OVERRIDE_COLUMNS))
    assert merged["ticker"].tolist() == ["BBT"]
    again = merge_overrides(merged, existing.assign(evidence="other wording"))
    assert len(again) == 1 and again["evidence"].iloc[0] == "e"


def test_override_facts_counts_member_days_in_dropped_ranges():
    overrides = pd.DataFrame([["BBT", "minute_store", "", "", 10, "e"],
                              ["JCI", "drop", "1900-01-01", "2011-12-31", 2, "e"]],
                             columns=OVERRIDE_COLUMNS)
    members = pd.DataFrame({"ticker": ["JCI"] * 3 + ["BBT"],
                            "date": pd.to_datetime(["2011-06-01", "2011-12-30",
                                                    "2012-01-03", "2011-06-01"])})
    facts = override_facts(overrides, members)
    assert facts == {"n_tickers": 2, "n_ticker_years": 12, "n_minute_store": 1,
                     "n_drop_tickers": 1, "dropped_member_days": 2}


def test_load_and_apply_overrides(tmp_path):
    path = tmp_path / "price_source_overrides.csv"
    path.write_text("ticker,action,start,end,n_years,evidence\n"
                    "BBT,minute_store,,,10,e\nJCI,drop,1900-01-01,2011-12-31,2,e\n")
    minute_only, ranges = load_price_source_overrides(path)
    assert minute_only == {"BBT"}
    df = pd.DataFrame({"date": pd.to_datetime(["2011-12-30", "2012-01-03"]), "close": [1.0, 2.0]})
    kept = drop_yfinance_ranges(df, ranges["JCI"])
    assert kept["close"].tolist() == [2.0]


def test_unknown_action_is_refused(tmp_path):
    path = tmp_path / "price_source_overrides.csv"
    path.write_text("ticker,action,start,end,n_years,evidence\nX,substitute,,,1,e\n")
    with pytest.raises(ValueError, match="unknown action"):
        load_price_source_overrides(path)
