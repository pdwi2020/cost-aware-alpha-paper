"""src/calibration/run_brier_calibration.py: the keys the calibration table reads."""

import pandas as pd

from src.calibration.run_brier_calibration import brier_summary


def test_summary_keys_and_counts():
    out = pd.DataFrame({
        "model": ["climatology", "logistic_uncalibrated", "logistic_isotonic"],
        "brier": [0.25, 0.2474, 0.2479], "ece": [0.0007, 0.0024, 0.0092],
        "bss": [0.0, 0.0104, 0.0085], "n_obs": [852007] * 3, "base_rate": [0.49] * 3,
    })
    s = brier_summary(out)
    assert s["calibration.logistic.bss_uncalibrated"] == 0.0104
    assert s["calibration.logistic.ece_climatology"] == 0.0007
    assert s["calibration.logistic.n_obs"] == 852007
    assert len(s) == 11
