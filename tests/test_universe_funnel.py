"""Survivorship statistics (R1-4f): overstatement vs non-member share."""

import pandas as pd
import pytest

from src.data.record_universe_funnel import survivorship_counts


def _toy():
    dates = pd.bdate_range("2020-01-01", periods=10)
    cells = pd.DataFrame([(t, d) for t in ("A", "B", "C") for d in dates],
                         columns=["ticker", "date"])
    # A member all 10 days, B member first 4 days, C never a member
    mem = pd.DataFrame([("A", d) for d in dates] + [("B", d) for d in dates[:4]],
                       columns=["ticker", "date"])
    return cells, mem


def test_overstatement_and_share_are_consistent():
    cells, mem = _toy()
    s = survivorship_counts(cells, mem)
    assert (s["union_cells"], s["member_cells"], s["nonmember_cells"]) == (30, 14, 16)
    o = s["overstatement_pct"] / 100
    assert o == pytest.approx(16 / 14)
    assert s["nonmember_share_pct"] == pytest.approx(100 * 16 / 30)
    assert s["nonmember_share_pct"] == pytest.approx(
        s["nonmember_share_from_overstatement_pct"])
    assert s["partial_member_tickers"] == 1          # B only
    assert s["tickers_member_with_prices"] == 2


def test_referee_arithmetic_39p2_is_28p2_not_35():
    o = 0.392
    assert round(100 * o / (1 + o), 1) == 28.2
