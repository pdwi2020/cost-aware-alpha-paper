"""tests/test_ta_fdr_power.py: the TA-FDR power study measures the deployed test.

Synthetic books only.

    python3 -m pytest tests/test_ta_fdr_power.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest import run_ta_fdr as ta  # noqa: E402
from src.backtest import run_ta_fdr_power as pw  # noqa: E402
from src.fdr.run_fdr import stationary_bootstrap_indices  # noqa: E402


def _books(T=600, m=8, seed=0):
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(T)
    G = 0.004 * (0.6 * common[:, None] + rng.standard_normal((T, m))) + 0.0003
    C = 0.0002 + 0.0001 * rng.random((T, m))
    return G, C


def test_resample_means_equal_the_direct_gather():
    G, _ = _books()
    idx = stationary_bootstrap_indices(G.shape[0], 21, 50, np.random.default_rng(1))
    assert np.allclose(pw.resample_means(G, idx), G[idx].mean(axis=1), atol=1e-15)


def test_p_values_match_the_stage_function_on_the_same_draws():
    G, C = _books()
    B = 400
    idx = stationary_bootstrap_indices(G.shape[0], 21, B, np.random.default_rng(2))
    D = pw.resample_means(G, idx) - G.mean(axis=0)
    D.sort(axis=0)
    mine = pw.p_upper(D, G.mean(axis=0) - C.mean(axis=0))
    feats = [f"f{j}" for j in range(G.shape[1])]
    ref = ta.compute_bootstrap_pvalues(
        {f: G[:, j] for j, f in enumerate(feats)}, {f: C[:, j] for j, f in enumerate(feats)},
        B=B, block_length=21, rng=None, idx_matrix=idx)
    assert np.allclose(mine, ref.loc[feats, "p_net"].to_numpy())


def test_world_has_zero_net_mean_in_expectation_and_keeps_costs():
    G, C = _books()
    idx = np.arange(G.shape[0])                       # identity resample
    Gw, Cw = pw.world(G, C, idx)
    assert np.allclose(Gw.mean(axis=0) - Cw.mean(axis=0), 0.0, atol=1e-15)
    assert np.array_equal(Cw, C)


def test_null_draws_do_not_move_with_a_shift():
    G, _ = _books()
    idx = stationary_bootstrap_indices(G.shape[0], 21, 100, np.random.default_rng(3))
    D0 = pw.resample_means(G, idx) - G.mean(axis=0)
    D1 = pw.resample_means(G + 0.01, idx) - (G + 0.01).mean(axis=0)
    assert np.allclose(D0, D1, atol=1e-14)


def test_power_rises_with_s_and_strong_plants_are_found():
    G, C = _books(T=2000, m=10)
    rng = np.random.default_rng(4)
    sd = (G - C).std(axis=0, ddof=1)
    rows = []
    for w in range(30):
        idx_o = stationary_bootstrap_indices(G.shape[0], 21, 1, rng)[0]
        Gw, Cw = pw.world(G, C, idx_o)
        idx_i = stationary_bootstrap_indices(G.shape[0], 21, 300, rng)
        for r in pw.score_world(Gw, Cw, idx_i, sd, {1: np.array([w % 10])},
                                s_grid=(0.0, 1.0, 4.0)):
            rows.append({"track": "t", "world": w, **r})
    summ = pw.summarise(pd.DataFrame(rows))
    curve = summ[summ.k == 1].set_index("S")["power_bh"]
    assert curve.loc[0.0] <= curve.loc[1.0] <= curve.loc[4.0]
    assert curve.loc[4.0] > 0.9
    glob = summ[summ.k == 0].iloc[0]
    assert glob["fwer_bh"] <= 0.25              # 30 worlds; nominal q = 0.10
    assert 0.0 <= glob["size_p05"] <= 0.15


def test_summary_counts_planted_and_false_separately():
    rows = pd.DataFrame([
        {"track": "t", "world": 0, "k": 1, "S": 1.0, "n_cert_bh": 2, "n_cert_bhy": 1,
         "n_false_bh": 1, "n_false_bhy": 0, "n_planted_bh": 1, "n_planted_bhy": 1,
         "n_p05": 3, "m": 10},
        {"track": "t", "world": 1, "k": 1, "S": 1.0, "n_cert_bh": 0, "n_cert_bhy": 0,
         "n_false_bh": 0, "n_false_bhy": 0, "n_planted_bh": 0, "n_planted_bhy": 0,
         "n_p05": 0, "m": 10},
    ])
    s = pw.summarise(rows).iloc[0]
    assert s["power_bh"] == 0.5 and s["power_bhy"] == 0.5
    assert s["fdr_bh"] == pytest.approx(0.25)       # (1/2 + 0/1) / 2
    assert s["fwer_bh"] == 0.5
    assert s["size_p05"] == pytest.approx((3 / 9 + 0) / 2)


@pytest.mark.parametrize("pw_curve, level, expected", [
    ([0.0, 0.2, 0.6, 0.9], 0.5, 1.0 + (0.5 - 0.2) / 0.4),
    ([0.0, 0.2, 0.3, 0.4], 0.5, float("nan")),
    ([0.7, 0.8, 0.9, 1.0], 0.5, 0.0),
])
def test_sharpe_at_power(pw_curve, level, expected):
    curve = pd.DataFrame({"S": [0.0, 1.0, 2.0, 3.0], "power_bh": pw_curve})
    got = pw.sharpe_at_power(curve, "power_bh", level)
    assert (np.isnan(got) and np.isnan(expected)) or got == pytest.approx(expected)
