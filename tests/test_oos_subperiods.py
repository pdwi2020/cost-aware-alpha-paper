"""src/backtest/run_oos_subperiods.py: per-year rows of the exploratory book."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.run_oos_subperiods import year_rows


def _book(start, periods, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=periods)
    gross = rng.normal(0.0002, 0.005, periods)
    cost = np.full(periods, 0.0001)
    return pd.DataFrame({"gross_pnl": gross, "net_pnl": gross - cost,
                         "total_cost": cost}, index=idx)


def test_one_row_per_year_with_its_days():
    rows = year_rows(_book("2022-01-03", 780), "track_a")
    assert [r["period"] for r in rows] == ["2022", "2023", "2024"]
    assert sum(r["n_days"] for r in rows) <= 780
    assert all(r["net_sr"] < r["gross_sr"] for r in rows)


def test_a_book_from_another_window_is_rejected():
    # The 2025 validation book has no 2022-2024 days: this used to pass silently.
    with pytest.raises(ValueError, match="wrong input file"):
        year_rows(_book("2025-01-02", 140), "track_a")
