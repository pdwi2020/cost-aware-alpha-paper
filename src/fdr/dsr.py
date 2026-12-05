"""Deflated Sharpe Ratio (Bailey and Lopez de Prado 2014): the one implementation.

    DSR = Phi( (SR - E[max SR_N]) / SE(SR) )

All three quantities are per-period (here: per trading day) numbers inside the
calculation and are reported annualised by sqrt(252); DSR is invariant to that
scaling, so the printed table can be rebuilt from its own columns.

    E[max SR_N] = sharpe_std * [ (1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e)) ]
    SE(SR)      = sqrt( (1 - skew * SR + (kurt - 1)/4 * SR^2) / (T - 1) )

``sharpe_std`` is the cross-trial standard deviation of the Sharpe ratio under
the null. For a daily-return search it is not observable from one series, so the
convention (used throughout the paper) is sharpe_std = SE(SR): every trial's
Sharpe ratio is, under the null, estimated with the same sampling error.

Callers:
    src.fdr.run_pbo_selection_path   (daily deployed book, headline N = 54)
    src.fdr.run_dsr                  (the DSR-versus-N table)
    src.fdr.pbo_cscv.deflated_sharpe_ratio  (fold-level IC information ratio;
        delegates the E[max] and Phi steps here, keeps its iid-normal SE)
"""

from __future__ import annotations

import numpy as np
from scipy import stats

EULER_MASCHERONI = 0.5772156649015329
TRADING_DAYS = 252


def expected_max_multiplier(n_trials: int) -> float:
    """E[max of n standard-normal Sharpe ratios], Euler-Mascheroni form."""
    n = max(int(n_trials), 2)
    return float(
        (1.0 - EULER_MASCHERONI) * stats.norm.ppf(1.0 - 1.0 / n)
        + EULER_MASCHERONI * stats.norm.ppf(1.0 - 1.0 / (n * np.e))
    )


def dsr_from_inputs(sr: float, e_max_sr: float, se_sr: float) -> float:
    """Phi((SR - E[max SR]) / SE(SR)): the formula as printed in the paper."""
    if not np.isfinite(se_sr) or se_sr <= 0:
        return float("nan")
    return float(stats.norm.cdf((sr - e_max_sr) / se_sr))


def sharpe_standard_error(sr: float, skew: float, kurt: float, T: int) -> float:
    """Mertens (2002) / Bailey-LdP standard error; kurt is NON-excess (normal = 3)."""
    var = (1.0 - skew * sr + 0.25 * (kurt - 1.0) * sr ** 2) / (T - 1)
    return float(np.sqrt(var)) if var > 0 else float("nan")


def deflated_sharpe(returns: np.ndarray, n_trials: int) -> dict:
    """DSR of one daily return series against a search of ``n_trials``.

    Returns per-day and annualised Sharpe, E[max SR], SE(SR), the observed
    skew and (non-excess) kurtosis, T, and the DSR.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    T = len(r)
    sd = r.std(ddof=1) if T > 1 else 0.0
    if T < 30 or sd < 1e-15:
        return {"dsr": float("nan"), "sr_ann": float("nan"), "T": int(T)}

    sr = float(r.mean() / sd)
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    n = max(int(n_trials), 2)
    se = sharpe_standard_error(sr, skew, kurt, T)
    e_max = expected_max_multiplier(n) * se          # sharpe_std = SE(SR)
    ann = np.sqrt(TRADING_DAYS)
    return {
        "dsr": dsr_from_inputs(sr, e_max, se),
        "sr_ann": sr * ann,
        "expected_max_sr_ann": e_max * ann,
        "se_sr_ann": se * ann,
        "T": int(T),
        "n_trials": n,
        "skew": skew,
        "kurtosis": kurt,
    }


def dsr_table(returns: np.ndarray, trial_counts) -> list[dict]:
    """One ``deflated_sharpe`` record per trial count."""
    return [deflated_sharpe(returns, n) for n in trial_counts]
