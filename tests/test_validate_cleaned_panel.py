"""src/data/validate_cleaned_panel.py: per-source summary of the panel validation."""
import math

import pandas as pd


def test_summarise_splits_by_source_and_names_the_worst_yfinance_cases():
    from src.data.validate_cleaned_panel import summarise
    df = pd.DataFrame({
        "ticker": ["AAA", "BBB", "CCC", "DDD"],
        "return_correlation": [0.999, 0.49, 0.75, 0.30],
        "n_flagged_gt50pct": [0, 1, 0, 2],
        "n_confirmed_artefact": [0, 1, 0, 0],
    })
    source = {"AAA": "yfinance", "BBB": "yfinance", "CCC": "yfinance",
              "DDD": "minute", "EEE": "minute", "FFF": "yfinance"}
    out = summarise(df, ["EEE", "FFF"], source)

    assert (out["n_tickers"], out["n_validated"], out["n_unmatched"]) == (6, 4, 2)
    assert out["n_flagged_total"] == 3 and out["n_confirmed_artefact"] == 1
    yf, mn = out["by_source"]["yfinance"], out["by_source"]["minute"]
    assert (yf["n_tickers"], yf["n_validated"], yf["n_unmatched"]) == (4, 3, 1)
    assert yf["corr_median"] == 0.75
    assert yf["worst"] == [{"ticker": "BBB", "corr": 0.49}, {"ticker": "CCC", "corr": 0.75}]
    # with the day of largest disagreement, the worst cases carry it in percent
    df["max_diff_date"] = ["2020-01-02", "2018-07-10", "2016-07-05", "2019-01-01"]
    df["max_diff_ours"], df["max_diff_theirs"] = [0.0, -0.821, 0.036, 0.1], [0.0, 0.115, 0.612, 0.1]
    worst = summarise(df, ["EEE", "FFF"], source)["by_source"]["yfinance"]["worst"][0]
    assert worst["date"] == "2018-07-10"
    assert round(worst["ours_pct"], 1) == -82.1 and round(worst["theirs_pct"], 1) == 11.5
    assert (mn["n_tickers"], mn["n_validated"], mn["n_unmatched"]) == (2, 1, 1)
    assert "worst" not in mn and mn["n_flagged_total"] == 2


def test_summarise_handles_a_source_with_nothing_validated():
    from src.data.validate_cleaned_panel import summarise
    df = pd.DataFrame({"ticker": ["AAA"], "return_correlation": [0.99],
                       "n_flagged_gt50pct": [0], "n_confirmed_artefact": [0]})
    out = summarise(df, ["ZZZ"], {"AAA": "yfinance", "ZZZ": "minute"})
    assert out["by_source"]["minute"]["n_validated"] == 0
    assert math.isnan(out["by_source"]["minute"]["corr_median"])


def test_member_day_moves_counts_only_member_days_and_jumps_across_gaps():
    from src.data.validate_cleaned_panel import member_day_moves
    d = pd.to_datetime
    panel = pd.DataFrame({
        "ticker": ["AAA"] * 4 + ["BBB"] * 3,
        "date": d(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07",
                   "2021-02-01", "2021-10-04", "2021-10-05"]),
        "close": [10.0, 16.0, 16.5, 30.0, 12.0, 22.0, 22.1],
        "source": ["yfinance"] * 4 + ["minute"] * 3,
    })
    membership = pd.DataFrame({
        "ticker": ["AAA", "AAA", "BBB", "BBB"],
        "date": d(["2020-01-03", "2020-01-06", "2021-10-04", "2021-10-05"]),
    })
    moves = member_day_moves(panel, membership)
    # AAA +60% on a member-day counts; its +82% on 01-07 is not a member-day.
    # BBB's symbol changes hands across a gap: +83% on its first member-day.
    assert list(zip(moves.ticker, moves.date.dt.strftime("%m-%d"))) == [("AAA", "01-03"), ("BBB", "10-04")]
    assert list(moves.source) == ["yfinance", "minute"]
