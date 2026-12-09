"""src/calibration/run_aci.py: the coverage summary the paper quotes."""

import pandas as pd
import pytest

from src.calibration.run_aci import aci_summary


def test_summary_means_and_shock_fold_in_percent():
    out = pd.DataFrame({
        "track": ["track_a"] * 3,
        "fold": [2019, 2020, 2021],
        "static_coverage": [0.90, 0.75, 0.89],
        "aci_coverage": [0.90, 0.88, 0.90],
    })
    s = aci_summary(out)
    assert s["aci.track_a.static_mean_pct"] == pytest.approx(84.6667, abs=1e-3)
    assert s["aci.track_a.static_2020_pct"] == pytest.approx(75.0)
    assert s["aci.track_a.aci_2020_pct"] == pytest.approx(88.0)


def test_summary_requires_the_shock_fold():
    out = pd.DataFrame({"track": ["track_a"], "fold": [2019],
                        "static_coverage": [0.9], "aci_coverage": [0.9]})
    with pytest.raises(ValueError):
        aci_summary(out)


def test_summary_accepts_string_fold_ids():
    out = pd.DataFrame({"track": ["track_b"] * 2, "fold": ["2019", "2020"],
                        "static_coverage": [0.9, 0.73], "aci_coverage": [0.9, 0.88]})
    assert aci_summary(out)["aci.track_b.static_2020_pct"] == pytest.approx(73.0)


def test_summary_mean_absolute_error():
    out = pd.DataFrame({"track": ["track_a"] * 2, "fold": [2019, 2020],
                        "static_coverage": [0.92, 0.80], "aci_coverage": [0.90, 0.88],
                        "target_coverage": [0.9, 0.9]})
    s = aci_summary(out)
    assert s["aci.track_a.static_mad_pp"] == pytest.approx(6.0)
    assert s["aci.track_a.aci_mad_pp"] == pytest.approx(1.0)
