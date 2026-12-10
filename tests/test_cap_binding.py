"""The cap-binding diagnostic replays the deployed pre-cap weights correctly."""

import numpy as np
import pandas as pd

from src.diagnostics.record_cap_binding import cap_binding_summary, precap_weights


def _panel():
    dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
    # Day 1: one long name (largest |w| 0.5); day 2: two longs at 0.25 each.
    signal = pd.DataFrame({"A": [1.0, 3.0], "B": [2.0, 3.0], "C": [3.0, 1.0],
                           "D": [9.0, 1.0]}, index=dates)
    eligible = pd.DataFrame({"A": [True, True], "B": [True, True], "C": [True, True],
                             "D": [False, True]}, index=dates)
    return signal, eligible


def test_weights_are_dollar_neutral_and_gross_normalised():
    signal, eligible = _panel()
    w = precap_weights(signal, eligible, gross=1.0)
    assert np.allclose(w.sum(axis=1), 0.0)
    assert np.allclose(w.abs().sum(axis=1), 1.0)


def test_ineligible_and_missing_names_hold_nothing():
    signal, eligible = _panel()
    w = precap_weights(signal, eligible.drop(columns="C"))
    assert w["C"].isna().all()                # absent from the mask
    assert pd.isna(w.loc["2020-01-02", "D"])  # ineligible that day


def test_summary_counts_dates_above_the_cap():
    signal, eligible = _panel()
    w = precap_weights(signal, eligible)
    largest = w.abs().max(axis=1)
    s = cap_binding_summary(w, cap=float(largest.min()))
    assert s["n_dates"] == 2
    assert s["max_precap_weight"] == largest.max()
    assert s["n_dates_cap_binds"] == 1
    assert cap_binding_summary(w, cap=1.0)["n_dates_cap_binds"] == 0
