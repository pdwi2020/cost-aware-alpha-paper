"""tools/record_battery.py: the conformal fold summary."""

import pandas as pd
import pytest

from tools.record_battery import conformal_summary


def test_conformal_summary():
    g = pd.DataFrame({"fold": ["2019", "2020", "2021"], "coverage": [0.90, 0.75, 0.92],
                      "coverage_calm": [0.9, 0.8, 0.9], "coverage_stressed": [0.9, 0.7, 0.95],
                      "q_hat": [0.05, 0.06, 0.04], "q_hat_calm": [0.04, 0.05, 0.03],
                      "q_hat_stressed": [0.08, 0.08, 0.08]})
    s = conformal_summary(g)
    assert s["excl_2020_pct"] == pytest.approx(91.0)
    assert s["q_hat_min"] == 0.04 and s["q_hat_max"] == 0.06
    assert s["q_calm_over_stressed"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="one 2020 fold"):
        conformal_summary(g.iloc[[0, 2]])
