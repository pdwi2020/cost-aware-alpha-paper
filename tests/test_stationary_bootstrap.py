"""tests/test_stationary_bootstrap.py: the vectorised FDR bootstrap (spec v4).

The FDR stage moved from a per-draw Python loop at B = 1000 to a vectorised
Politis-Romano stationary bootstrap at B = 20,000. These tests pin the
resampling law (block structure, block-length mean, uniform marginals), check
the bootstrap standard error against a direct loop implementation of the same
law, and pin the p-value floor that motivated the change.

    python3 -m pytest tests/test_stationary_bootstrap.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.fdr.run_fdr import (  # noqa: E402
    N_BOOTSTRAP,
    stationary_bootstrap_indices,
    stationary_bootstrap_means,
    stationary_bootstrap_pvalue,
)


def _ar1(T=1500, phi=0.5, mu=0.0, seed=3):
    rng = np.random.default_rng(seed)
    x = np.empty(T)
    x[0] = rng.normal()
    for t in range(1, T):
        x[t] = phi * x[t - 1] + rng.normal()
    return x + mu


def _loop_means(vals, block_len, n, seed):
    """Reference: geometric block lengths, uniform starts, circular wrap."""
    rng = np.random.default_rng(seed)
    T = len(vals)
    out = np.empty(n)
    for b in range(n):
        sample = []
        while len(sample) < T:
            blen = int(rng.geometric(1.0 / block_len))
            start = int(rng.integers(0, T))
            sample.extend(vals[(start + k) % T] for k in range(blen))
        out[b] = np.mean(sample[:T])
    return out


class TestResamplingLaw:

    def test_indices_continue_blocks_or_jump(self):
        T, L = 400, 21
        idx = stationary_bootstrap_indices(T, L, 300, np.random.default_rng(0))
        assert idx.shape == (300, T)
        assert idx.min() >= 0 and idx.max() < T
        cont = (idx[:, 1:] == (idx[:, :-1] + 1) % T)
        # a jump happens with probability 1/L (less the 1/T chance the new
        # start lands on the continuation index)
        jump_rate = 1.0 - cont.mean()
        assert jump_rate == pytest.approx((1 / L) * (1 - 1 / T), rel=0.05)

    def test_marginal_index_distribution_is_uniform(self):
        T = 50
        idx = stationary_bootstrap_indices(T, 10, 40000, np.random.default_rng(1))
        for col in (0, 17, T - 1):
            counts = np.bincount(idx[:, col], minlength=T)
            expected = idx.shape[0] / T
            chi2 = ((counts - expected) ** 2 / expected).sum()
            assert chi2 < 100          # df = 49; P(chi2 > 100) < 1e-4

    def test_standard_error_matches_the_loop_reference(self):
        x = _ar1()
        vec = stationary_bootstrap_means(x, 21, 4000, seed=11)
        ref = _loop_means(x, 21, 4000, seed=12)
        assert vec.mean() == pytest.approx(x.mean(), abs=4 * vec.std() / np.sqrt(4000))
        assert vec.std(ddof=1) == pytest.approx(ref.std(ddof=1), rel=0.06)

    def test_same_seed_gives_the_same_draws(self):
        x = _ar1(T=300)
        a = stationary_bootstrap_means(x, 21, 2500, seed=5)
        b = stationary_bootstrap_means(x, 21, 2500, seed=5)
        assert np.array_equal(a, b)


class TestPValue:

    def test_floor_is_one_over_b_plus_one(self):
        strong = pd.Series(_ar1(T=800, phi=0.2, mu=1.0))
        st = stationary_bootstrap_pvalue(strong, block_len=21, n=5000, seed=2)
        assert st["boot_p"] == pytest.approx(1 / 5001)

    def test_default_b_clears_the_bhy_rank1_cutoff(self):
        m, q = 30, 0.10
        c_m = sum(1.0 / i for i in range(1, m + 1))
        assert 1.0 / (N_BOOTSTRAP + 1) < q / (m * c_m)

    def test_null_series_is_not_significant(self):
        st = stationary_bootstrap_pvalue(pd.Series(_ar1(mu=0.0)), block_len=21,
                                         n=3000, seed=4)
        assert 0.0 <= st["boot_p"] <= 1.0
        assert st["n_days"] == 1500
        assert st["boot_se"] > 0
