"""window_risk_metrics: drawdown, Calmar, hit rate and trading days (R1 point 5c)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from record_synthesis import window_risk_metrics  # noqa: E402


def _series(values):
    return pd.Series(values, index=pd.bdate_range("2025-01-02", periods=len(values)))


def test_drawdown_from_compounded_peak():
    # +10%, -20%, +5%: peak 1.10, trough 0.88 -> drawdown 20%
    m = window_risk_metrics(_series([0.10, -0.20, 0.05]))
    assert m["max_dd_pct"] == pytest.approx(20.0)


def test_drawdown_counts_a_loss_on_day_one():
    # starting capital is the first peak, so an immediate loss is a drawdown
    m = window_risk_metrics(_series([-0.05, 0.01]))
    assert m["max_dd_pct"] == pytest.approx(5.0)


def test_calmar_is_annual_mean_over_drawdown():
    r = [0.01, -0.02, 0.015, 0.0, 0.005]
    m = window_risk_metrics(_series(r))
    assert m["calmar"] == pytest.approx(np.mean(r) * 252 / (m["max_dd_pct"] / 100))


def test_no_drawdown_gives_nan_calmar():
    m = window_risk_metrics(_series([0.01, 0.02, 0.0]))
    assert m["max_dd_pct"] == 0.0 and np.isnan(m["calmar"])


def test_hit_rate_ignores_flat_days():
    # one flat day (no position): 2 positive of 3 days with a position
    m = window_risk_metrics(_series([0.01, 0.0, -0.01, 0.02]))
    assert m["hit_rate"] == pytest.approx(2 / 3)
    assert m["n_flat_days"] == 1


def test_all_flat_window():
    m = window_risk_metrics(_series([0.0, 0.0]))
    assert np.isnan(m["hit_rate"]) and m["n_flat_days"] == 2 and m["max_dd_pct"] == 0.0


def test_trade_days_only_with_turnover():
    net = _series([0.0, 0.01, -0.01, 0.0])
    m = window_risk_metrics(net, _series([0.5, 0.0, 0.2, 0.0]))
    assert m["n_trade_days"] == 2
    assert "n_trade_days" not in window_risk_metrics(net)


def test_forward_positioned_window_ends_at_last_held_day():
    from record_synthesis import forward_positioned_metrics

    idx = pd.bdate_range("2025-12-24", periods=10)
    gross = [0.0, 0.01, -0.02, 0.015, 0.005, 0.0, 0.0, 0.0, 0.0, 0.0]
    cost = [0.0, 0.001, 0.0, 0.0, 0.0, 0.001, 0.0, 0.0, 0.0, 0.0]
    pnl = pd.DataFrame({"gross_pnl": gross, "net_pnl": np.subtract(gross, cost)}, index=idx)
    m = forward_positioned_metrics(pnl)
    assert m["n_days"] == 5
    assert m["window"] == f"{idx[0].date()}..{idx[4].date()}"
    sub = pnl["net_pnl"].iloc[:5]
    assert m["net_sharpe"] == pytest.approx(sub.mean() / sub.std(ddof=1) * np.sqrt(252))
    assert m["min_detectable_sharpe"] > 0


def test_forward_positioned_requires_a_position():
    from record_synthesis import forward_positioned_metrics

    flat = pd.DataFrame({"gross_pnl": [0.0, 0.0], "net_pnl": [0.0, 0.0]},
                        index=pd.bdate_range("2026-01-02", periods=2))
    with pytest.raises(ValueError):
        forward_positioned_metrics(flat)
