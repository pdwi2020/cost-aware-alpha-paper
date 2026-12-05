"""tests/test_record_rebal_grid.py: the cost-grid cross-check compares paths, not runs.

record_rebal_grid re-derives the daily and weekly in-sample book from the cost
grid and refuses to record when a DIFFERENT stage wrote another value for the
same key. Its own entry from a previous run is not a second path: comparing
against it stopped every re-run whose numbers had changed.

    python3 -m pytest tests/test_record_rebal_grid.py -q
"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import manifest  # noqa: E402

spec = importlib.util.spec_from_file_location("record_synthesis",
                                              ROOT / "tools" / "record_synthesis.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(manifest, "_MANIFEST_DIR", tmp_path)
    monkeypatch.setattr(manifest, "_MANIFEST_FILE", tmp_path / "manifest.json")
    monkeypatch.setattr(manifest, "_LOCK_FILE", tmp_path / ".manifest.lock")
    grid = tmp_path / "sensitivity_3d.parquet"
    pd.DataFrame([{"track": "track_a", "rebal_freq": 1, "spread_bps": rs.BASE_SPREAD_BPS,
                   "impact_coeff": rs.BASE_IMPACT_COEFF, "gross_pnl_sharpe": 0.25,
                   "net_pnl_sharpe": 0.03, "annual_turnover": 56.0,
                   "cost_drag_bps": 190.0, "net_pnl_annual": 0.002148}]).to_parquet(grid)
    monkeypatch.setattr(rs, "SENSITIVITY_3D", grid)
    return tmp_path


def test_own_previous_value_is_overwritten(sandbox):
    manifest.record("backtest.track_a.is_net_annual_pct_daily", 0.2588, stage="backtest",
                    meta={"source": "sensitivity_3d.parquet"})
    rs.record_rebal_grid()
    assert manifest.get("backtest.track_a.is_net_annual_pct_daily") == pytest.approx(0.2148)


def test_another_stage_disagreeing_is_an_error(sandbox):
    manifest.record("backtest.track_a.is_net_sharpe_daily", 0.05, stage="backtest",
                    meta={"source": "backtest_base.parquet"})
    with pytest.raises(ValueError, match="disagree"):
        rs.record_rebal_grid()


def test_another_stage_agreeing_passes(sandbox):
    manifest.record("backtest.track_a.is_net_sharpe_daily", 0.03, stage="backtest",
                    meta={"source": "backtest_base.parquet"})
    rs.record_rebal_grid()
    assert manifest.get("backtest.track_a.is_net_sharpe_daily") == 0.03
