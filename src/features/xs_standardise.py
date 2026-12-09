"""Cross-sectional winsorise and z-score per date: one rule for models and signals.

The manuscript (Section 4) states that every continuous feature is winsorised
at the 1st and 99th cross-sectional percentiles and z-scored per date. Until
spec v4 only the model suite did this; the composite signal and the
single-feature books summed RAW features, so a feature's influence on a book
was set by its units (corr_* ~0.2 cross-sectional sd, vwap_dev ~0.004) and not
by its weight, and amihud (~1e-10) never traded at all.

A date on which a feature is constant across names has nothing to rank, so its
z-scores are set to 0. "Constant" is judged relative to the feature's level:
an absolute floor (the model suite used sd < 1e-8) also caught amihud, whose
cross-sectional sd is about 1e-10, so the models saw it centred but unscaled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINSOR_Q = 0.01
CONST_REL_TOL = 1e-9


def constant_mask(sd: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """True where a cross-section is constant (sd ~ 0 relative to its mean)."""
    sd = np.asarray(sd, dtype=float)
    mu = np.asarray(mu, dtype=float)
    with np.errstate(invalid="ignore"):
        return ~(sd > CONST_REL_TOL * np.abs(mu)) & np.isfinite(sd)


def winsorise_zscore_rows(x: np.ndarray, q: float = WINSOR_Q) -> np.ndarray:
    """Winsorise at the q / 1-q quantiles and z-score each column of one cross-section.

    ``x`` is (n_names, n_features) for one date; NaN is ignored and kept.
    """
    lo = np.nanpercentile(x, q * 100, axis=0)
    hi = np.nanpercentile(x, (1 - q) * 100, axis=0)
    x = np.clip(x, lo, hi)
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    sd = np.where(constant_mask(sd, mu), 1.0, sd)
    return (x - mu) / sd


def winsorise_zscore_wide(wide: pd.DataFrame, q: float = WINSOR_Q) -> pd.DataFrame:
    """Same rule on a (date x ticker) frame, one cross-section per row."""
    lo = wide.quantile(q, axis=1)
    hi = wide.quantile(1 - q, axis=1)
    x = wide.clip(lower=lo, upper=hi, axis=0)
    mu = x.mean(axis=1)
    sd = x.std(axis=1, ddof=0)
    sd = sd.where(~constant_mask(sd.to_numpy(), mu.to_numpy()), 1.0)
    return x.sub(mu, axis=0).div(sd, axis=0)
