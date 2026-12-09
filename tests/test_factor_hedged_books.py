"""src/backtest/run_factor_hedged_books.py: trailing factor hedge."""

import numpy as np
import pandas as pd

from src.backtest.factor_alpha import FACTOR_COLUMNS
from src.backtest.run_factor_hedged_books import trailing_hedged


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    f = pd.DataFrame(rng.normal(0, 0.01, (n, len(FACTOR_COLUMNS))), index=idx,
                     columns=FACTOR_COLUMNS)
    beta = np.array([-0.2, 0.1, 0.0, 0.05, 0.0, 0.3])
    alpha = rng.normal(0.0002, 0.001, n)
    y = pd.Series(alpha + f.to_numpy() @ beta, index=idx)
    return y, f, pd.Series(alpha, index=idx)


def test_hedge_recovers_the_factor_free_part():
    y, f, alpha = _data()
    h = trailing_hedged(y, f, window=100)
    assert len(h) == len(y) - 100
    # With a constant true beta the hedged series is close to the alpha series.
    assert np.corrcoef(h, alpha.loc[h.index])[0, 1] > 0.9


def test_hedge_uses_no_future_data():
    y, f, _ = _data()
    h = trailing_hedged(y, f, window=100)
    y2, f2 = y.copy(), f.copy()
    y2.iloc[300:] += 1.0
    f2.iloc[300:] *= -5.0
    h2 = trailing_hedged(y2, f2, window=100)
    # Days before 300 are unchanged: their betas only saw days before them.
    pd.testing.assert_series_equal(h.iloc[: 300 - 100], h2.iloc[: 300 - 100])
