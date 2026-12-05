"""p-values and minimum detectable Sharpe of the OOS inference (R1-7d, R1-4e)."""

import numpy as np
from scipy import stats

from src.backtest.oos_inference import (
    inference_manifest_items, mds_ann, newey_west, required_days, window_inference)


def _series(T=144, seed=3):
    return np.random.default_rng(seed).normal(0.0002, 0.01, T)


def test_hac_p_is_two_sided_normal_p_of_t():
    # statsmodels HAC uses the standard normal (use_t=False), so p = 2 * sf(|t|).
    for T in (144, 167, 753):
        nw = newey_west(_series(T))
        assert abs(nw["nw_p"] - 2 * stats.norm.sf(abs(nw["nw_t"]))) < 1e-12
        # and it is NOT the Student-t p-value
        assert abs(nw["nw_p"] - 2 * stats.t.sf(abs(nw["nw_t"]), T - 1)) > 1e-6


def test_referee_example_t_minus_019_gives_p_0849():
    assert round(2 * stats.norm.sf(0.19), 3) == 0.849


def test_mds_formula_t144_is_3_71():
    assert round(mds_ann(144), 2) == 3.71
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    assert abs(mds_ann(144) - z * np.sqrt(252 / 144)) < 1e-12


def test_mds_depends_on_T_only_and_required_days_inverts_it():
    assert mds_ann(753) < mds_ann(144)
    T = required_days(0.5)
    assert abs(mds_ann(T) - 0.5) < 1e-9
    assert 7900 < T < 7915          # about 31 years


def test_manifest_items_carry_both_p_values_and_mds():
    inf = window_inference(_series(), B=200, seed=1)
    items = inference_manifest_items(inf)
    for k in ("net_sharpe_nw_t", "net_sharpe_nw_p", "net_sharpe_boot_p",
              "net_sharpe_ci90_lo", "mds_ann", "days_required_sr05"):
        assert k in items
    assert abs(items["net_sharpe_nw_p"]
               - 2 * stats.norm.sf(abs(items["net_sharpe_nw_t"]))) < 1e-12
    assert items["mds_ann"] == mds_ann(144)
