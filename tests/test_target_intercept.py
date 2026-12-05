"""tests/test_target_intercept.py: the intercept flag of the residual target (R1-7b).

The primary Track A target is r - beta'f (no intercept subtracted); the v3 target
r - alpha_hat - beta'f is kept only as a comparison.

    python3 -m pytest tests/test_target_intercept.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features.tier1_classic import compute_residualized_returns  # noqa: E402

WINDOW = 120


def _panel(n=150, t=300, seed=0, drift=None):
    """Zero-alpha world: iid returns around a one-factor structure."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=t)
    f = pd.DataFrame({"mkt": rng.normal(0, 0.01, t)}, index=idx)
    beta = rng.normal(1.0, 0.3, n)
    mu = np.zeros(n) if drift is None else drift
    r = f["mkt"].to_numpy()[:, None] * beta[None, :] + mu[None, :] \
        + rng.normal(0, 0.02, (t, n))
    return pd.DataFrame(r, index=idx, columns=[f"S{i}" for i in range(n)]), f


def test_primary_target_is_intercept_free_by_default():
    r, f = _panel(n=20, t=200)
    a = compute_residualized_returns(r, f, window=WINDOW)
    b = compute_residualized_returns(r, f, window=WINDOW, include_intercept=False)
    pd.testing.assert_frame_equal(a, b)


def test_track_a_builder_defaults_to_the_intercept_free_target():
    import inspect

    from src.features.build_features import compute_track_a
    assert inspect.signature(compute_track_a).parameters["include_intercept"].default is False


def test_primary_residual_is_return_minus_beta_times_factors():
    """The default residual equals r - beta'f with beta from the trailing OLS."""
    r, f = _panel(n=5, t=WINDOW + 5, seed=3)
    t = WINDOW + 2
    X = np.column_stack([f.iloc[t - WINDOW:t].to_numpy(), np.ones(WINDOW)])
    coef = np.linalg.lstsq(X, r.iloc[t - WINDOW:t].to_numpy(), rcond=None)[0]
    expected = r.iloc[t].to_numpy() - f.iloc[t].to_numpy() @ coef[:-1]
    got = compute_residualized_returns(r, f, window=WINDOW).iloc[t].to_numpy()
    assert np.allclose(got, expected, atol=1e-12)


def test_removing_the_intercept_adds_back_alpha_hat_exactly():
    """resid_no_int - resid_int = alpha_hat(t), the trailing intercept."""
    r, f = _panel(n=5, t=WINDOW + 5, seed=2)
    with_i = compute_residualized_returns(r, f, window=WINDOW, include_intercept=True)
    no_i = compute_residualized_returns(r, f, window=WINDOW)
    t = WINDOW + 2
    X = np.column_stack([f.iloc[t - WINDOW:t].to_numpy(), np.ones(WINDOW)])
    coef = np.linalg.lstsq(X, r.iloc[t - WINDOW:t].to_numpy(), rcond=None)[0]
    alpha_hat = coef[-1]
    assert np.allclose((no_i.iloc[t] - with_i.iloc[t]).to_numpy(), alpha_hat, atol=1e-12)


def test_residual_uses_only_the_trailing_window_before_t():
    r, f = _panel(n=8, t=WINDOW + 10, seed=4)
    base = compute_residualized_returns(r, f, window=WINDOW, include_intercept=False)
    t = WINDOW + 5
    r2 = r.copy()
    r2.iloc[t:] = 9.0            # shock day t and later: day t's own return is in the
    shocked = compute_residualized_returns(r2, f, window=WINDOW, include_intercept=False)
    # betas for day t come from days < t only; the residual moves one-for-one
    # with the day-t return and not through the coefficients
    d = (shocked.iloc[t] - base.iloc[t]).to_numpy()
    assert np.allclose(d, 9.0 - r.iloc[t].to_numpy(), atol=1e-10)


def test_null_world_with_intercept_target_manufactures_a_negative_trailing_return_ic():
    """With zero true alpha the trailing return is pure estimation noise, which
    the superseded intercept-subtracting target contains with the opposite sign."""
    r, f = _panel(n=300, t=WINDOW + 120, seed=1)
    with_i = compute_residualized_returns(r, f, window=WINDOW, include_intercept=True)
    no_i = compute_residualized_returns(r, f, window=WINDOW, include_intercept=False)
    ics = {"with": [], "without": []}
    for t in range(WINDOW + 5, WINDOW + 110, 3):
        feat = (1 + r.iloc[t - WINDOW:t]).prod() - 1          # trailing return, ends t-1
        fwd = lambda res: res.iloc[t:t + 5].sum()             # next 5 residual days
        ics["with"].append(spearmanr(feat, fwd(with_i))[0])
        ics["without"].append(spearmanr(feat, fwd(no_i))[0])
    assert np.mean(ics["with"]) < -0.05
    assert abs(np.mean(ics["without"])) < 0.04
