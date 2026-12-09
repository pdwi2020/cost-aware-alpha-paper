"""Case-study statistics (R1-4d): naive t vs HAC / bootstrap-implied t."""

import numpy as np
import pandas as pd

from src.fdr.record_feature_anatomy import anatomy_stats


def _ar1_ic(T=1500, rho=0.7, mu=-0.1, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 0.1, T)
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = rho * x[t - 1] + e[t]
    return pd.Series(mu + x, index=pd.bdate_range("2013-01-01", periods=T))


def test_naive_t_overstates_when_ic_is_autocorrelated():
    ic = _ar1_ic()
    st = anatomy_stats(ic, {"f": 0.001, "g": 0.5}, "f")
    assert abs(st["naive_t"]) > 1.5 * abs(st["hac_t"])
    assert abs(st["naive_t"]) > 1.5 * abs(st["boot_implied_t"])
    # the two dependence-robust statistics agree to the same order of magnitude
    assert 0.5 < st["hac_t"] / st["boot_implied_t"] < 2.0


def test_naive_t_formula_and_ci_implied_se():
    ic = _ar1_ic(rho=0.0)
    st = anatomy_stats(ic, {"f": 0.001}, "f")
    expected = ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))
    assert abs(st["naive_t"] - expected) < 1e-9
    # boot_se should be close to the 90% interval half-width / 1.645
    half = (st["boot_ci90_hi"] - st["boot_ci90_lo"]) / 2
    assert abs(half / 1.645 - st["boot_se"]) / st["boot_se"] < 0.15
    assert st["bh_adj_p"] == min(1.0, 0.001)


def test_default_case_study_feature_is_most_significant_with_ic_tiebreak():
    import pandas as pd
    from src.fdr.record_feature_anatomy import most_significant_feature
    res = pd.DataFrame({
        "track": ["track_a", "track_a", "track_a", "track_b"],
        "feature": ["a", "b", "c", "z"],
        "boot_p": [0.01, 0.01, 0.2, 0.0001],
        "ic_bar": [0.01, -0.03, 0.5, 0.9],
    })
    assert most_significant_feature(res, "track_a") == "b"
    assert most_significant_feature(res, "track_b") == "z"
