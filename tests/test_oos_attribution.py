"""src/backtest/run_oos_attribution.py: groups partition the book; metrics."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.run_oos_attribution import book_metrics, group_members


def test_groups_partition_the_selected_features():
    sel = ["vol_21d", "ret_5d", "vwap_dev", "corr_XLE", "beta_x_vix"]
    g = group_members(sel)
    assert g == {"momentum": ["ret_5d"], "sector": ["corr_XLE"],
                 "liq_vol": ["vol_21d", "vwap_dev"], "macro": ["beta_x_vix"]}


def test_a_feature_outside_every_group_is_an_error():
    with pytest.raises(ValueError, match="no group"):
        group_members(["vol_21d", "not_a_feature"])


def test_book_metrics_cost_drag_and_net_below_gross():
    rng = np.random.default_rng(1)
    gross = pd.Series(rng.normal(0.0004, 0.005, 500))
    pnl = pd.DataFrame({"gross_pnl": gross, "net_pnl": gross - 0.0001})
    m = book_metrics(pnl)
    assert m["cost_drag_bps"] == pytest.approx(252.0)
    assert m["net_sr"] < m["gross_sr"]
