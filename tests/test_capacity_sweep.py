"""Capacity-sweep bookkeeping (R1-7c): drag components sum to the total."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.run_aum_sweep import drag_components, eta_tag


def _pnl(n=50, seed=0):
    rng = np.random.default_rng(seed)
    s, i, b = (rng.uniform(0, 1e-4, n) for _ in range(3))
    return pd.DataFrame({"spread_cost": s, "impact_cost": i, "borrow_cost": b,
                         "total_cost": s + i + b})


def test_drag_components_sum_to_total_and_scale_to_bps_per_year():
    pnl = _pnl()
    d = drag_components(pnl)
    assert d["spread_bps_yr"] + d["impact_bps_yr"] + d["borrow_bps_yr"] == pytest.approx(
        d["drag_bps_yr"])
    assert d["drag_bps_yr"] == pytest.approx(pnl["total_cost"].mean() * 252 * 1e4)


def test_inconsistent_components_are_rejected():
    pnl = _pnl()
    pnl["total_cost"] += 1e-5
    with pytest.raises(AssertionError):
        drag_components(pnl)


def test_eta_tag_is_dot_free():
    assert eta_tag(0.142) == "0p142"
    assert eta_tag(1.0) == "1"
    assert eta_tag(0.1) == "0p1"
