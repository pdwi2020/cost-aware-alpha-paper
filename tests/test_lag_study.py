"""tests/test_lag_study.py: the explicit-lag inputs are laid out as documented and see no future.

    python3 -m pytest tests/test_lag_study.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models import run_lag_study as ls  # noqa: E402


@pytest.fixture(scope="module")
def ohlcv():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2019-01-01", periods=80)
    rows = []
    for t in range(12):
        px = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, len(dates))))
        for d, c in zip(dates, px):
            o = c * np.exp(rng.normal(0, 0.005))
            rows.append((f"T{t}", d, o, max(o, c) * 1.01, min(o, c) * 0.99, c,
                         rng.integers(1e5, 1e6)))
    return pd.DataFrame(rows, columns=["ticker", "date", "open", "high", "low", "close", "volume"])


def test_lag_matrix_layout():
    cube = np.random.default_rng(1).normal(size=(len(ls.SERIES), 6, 4)).astype(np.float32)
    d_idx, t_idx = np.array([5, 2, 0]), np.array([1, 3, 0])
    X = ls.lag_matrix(cube, d_idx, t_idx, L=3)
    assert X.shape == (3, len(ls.SERIES) * 3)
    for s in range(len(ls.SERIES)):
        for lag in range(3):
            assert X[0, s * 3 + lag] == cube[s, 5 - lag, 1]
    assert X[2, 1] == 0.0 and X[2, 2] == 0.0                   # before the data: zero
    assert X[1, 2] == cube[0, 0, 3]


def test_base_series_are_causal(ohlcv):
    base = ls.base_series(ohlcv)
    cut = ohlcv["date"].sort_values().unique()[50]
    future = ohlcv.copy()
    later = future["date"] > cut
    for c in ("open", "high", "low", "close"):
        future.loc[later, c] *= 2.0
    future.loc[later, "volume"] *= 7
    again = ls.base_series(future)
    for name in ls.SERIES:
        pd.testing.assert_frame_equal(base[name].loc[:cut], again[name].loc[:cut])


def test_standardised_cube_is_unit_scale(ohlcv):
    cube, dates, tickers = ls.standardised_arrays(ls.base_series(ohlcv))
    assert cube.shape == (len(ls.SERIES), len(dates), len(tickers))
    day = cube[0, 40]
    assert abs(day.mean()) < 1e-5 and day.std() == pytest.approx(1.0, abs=1e-4)
    assert np.isfinite(cube).all()


def test_fit_predict_returns_both_models():
    rng = np.random.default_rng(2)
    dates = np.repeat(np.arange(60), 40)
    X = rng.normal(size=(len(dates), 10)).astype(np.float32)
    y = (0.3 * X[:, 0] + rng.normal(size=len(dates))).astype(np.float32)
    out = ls.fit_predict(X, y, dates, X[:200])
    assert set(out) == {"ridge", "lgbm"} and out["ridge"].shape == (200,)
    assert np.corrcoef(out["ridge"], X[:200, 0])[0, 1] > 0.9
