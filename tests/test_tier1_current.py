"""build_features_all refuses Tier 1 features built from an older price panel."""

import os

import pandas as pd
import pytest

from src.features.build_features_all import attach_eligibility, require_current_tier1


def test_tier1_older_than_panel_is_refused(tmp_path):
    tier1, panel = tmp_path / "features_tier1.parquet", tmp_path / "daily_ohlcv_v3.parquet"
    tier1.write_bytes(b"x")
    panel.write_bytes(b"x")
    os.utime(tier1, (1_000, 1_000))
    os.utime(panel, (2_000, 2_000))
    with pytest.raises(SystemExit, match="older than"):
        require_current_tier1(tier1, panel)
    os.utime(tier1, (3_000, 3_000))
    require_current_tier1(tier1, panel)


def test_feature_rows_without_a_price_row_are_refused():
    idx = pd.MultiIndex.from_tuples([("A", "2020-01-02"), ("B", "2020-01-02")],
                                    names=["ticker", "date"])
    out = pd.DataFrame(index=idx)
    s0 = pd.Series([True, False], index=idx)
    assert attach_eligibility(out, s0).tolist() == [True, False]
    with pytest.raises(SystemExit, match="1 feature rows have no price-panel row"):
        attach_eligibility(out, s0.iloc[:1])
