"""tests/test_clean_prices.py: price reconstruction anchored on each ticker's own first close.

    python3 -m pytest tests/test_clean_prices.py -q
"""
import numpy as np
import pandas as pd

from src.features.clean_prices import reconstruct_clean_prices

CAP = 0.50


def _panel():
    dates = pd.bdate_range("2020-01-01", periods=8)
    early = [10.0, 11.0, 12.1, 30.0, 31.5, 31.5, 33.0, 34.0]   # day 3 is a +148% artefact
    late = [np.nan, np.nan, np.nan, 50.0, 52.5, 49.0, 49.0, 51.0]
    return pd.DataFrame({"EARLY": early, "LATE": late}, index=dates)


def test_late_lister_is_not_all_nan():
    clean, _, _ = reconstruct_clean_prices(_panel(), CAP)
    assert clean["LATE"].notna().sum() == 5


def test_first_valid_day_equals_actual_close_for_both_kinds():
    raw = _panel()
    clean, _, _ = reconstruct_clean_prices(raw, CAP)
    assert clean["EARLY"].iloc[0] == raw["EARLY"].iloc[0]
    assert clean["LATE"].iloc[3] == raw["LATE"].iloc[3]


def test_pre_inception_stays_nan():
    clean, _, _ = reconstruct_clean_prices(_panel(), CAP)
    assert clean["LATE"].iloc[:3].isna().all()


def test_both_kinds_evolve_by_the_clipped_returns():
    raw = _panel()
    clean, r_clean, clipped = reconstruct_clean_prices(raw, CAP)
    for col, first in (("EARLY", 0), ("LATE", 3)):
        s = clean[col].iloc[first:]
        np.testing.assert_allclose(s.pct_change().iloc[1:].values,
                                   r_clean[col].iloc[first + 1:].values, atol=1e-12)
    assert bool(clipped["EARLY"].iloc[3]) and clipped.values.sum() == 1
    assert r_clean["EARLY"].iloc[3] == CAP


def test_late_lister_matches_the_same_series_listed_early():
    """A ticker is cleaned identically whether it starts on row 0 or on row 3."""
    raw = _panel()
    shifted = pd.DataFrame({"X": raw["LATE"].iloc[3:].values},
                           index=raw.index[3:])
    full, _, _ = reconstruct_clean_prices(raw, CAP)
    alone, _, _ = reconstruct_clean_prices(shifted, CAP)
    np.testing.assert_allclose(full["LATE"].iloc[3:].values, alone["X"].values, atol=1e-12)


def test_all_nan_ticker_stays_all_nan():
    raw = _panel().assign(GONE=np.nan)
    clean, _, _ = reconstruct_clean_prices(raw, CAP)
    assert clean["GONE"].isna().all()
