"""tests/test_xs_standardise.py: one winsorise + z-score rule for models and signals.

spec v4 (feature_standardisation_in_signals): the composite and the
single-feature books now standardise each feature per date as the manuscript
states; the model suite already did. These tests pin that both paths use the
same rule, that a feature's units no longer set its influence, that the
constant-date guard is relative (amihud's ~1e-10 cross-sectional sd is not
"constant"), and that standardise=False still reproduces the v3 signal.

    python3 -m pytest tests/test_xs_standardise.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest.generate_signals import feature_signal_wide, generate_composite_signal  # noqa: E402
from src.features.xs_standardise import (  # noqa: E402
    constant_mask, winsorise_zscore_rows, winsorise_zscore_wide)
from src.models.model_suite import _xs_winsorize_zscore  # noqa: E402


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", periods=15)
    tickers = [f"T{i:02d}" for i in range(40)]
    rows = []
    for d in dates:
        for t in tickers:
            if t == "T39" and d < dates[5]:
                continue                                   # late lister: absent
            rows.append((t, d, rng.normal(0.2, 0.2), 1e-9 * np.exp(rng.normal(0, 1.5)),
                         rng.standard_t(3) * 0.01))
    df = pd.DataFrame(rows, columns=["ticker", "date", "big", "tiny", "fat"])
    df.loc[(df.ticker == "T03") & (df.date == dates[2]), "big"] = np.nan
    df.loc[df.date == dates[7], "fat"] = np.nan            # whole cross-section missing
    return df.set_index(["ticker", "date"]).sort_index()


def test_models_and_signals_use_the_same_rule(panel):
    cols = ["big", "tiny", "fat"]
    X = panel[cols].to_numpy(float)
    dates = panel.index.get_level_values("date").to_numpy()
    model = pd.DataFrame(_xs_winsorize_zscore(X, dates), index=panel.index, columns=cols)
    for f in cols:
        wide = winsorise_zscore_wide(panel[f].unstack("ticker"))
        a, b = wide.stack().sort_index(), model[f].swaplevel().sort_index().dropna()
        a.index.names = b.index.names
        assert np.allclose(a.reindex(b.index), b, atol=1e-10)


def test_tiny_units_are_scaled_not_treated_as_constant(panel):
    wide = winsorise_zscore_wide(panel["tiny"].unstack("ticker"))
    sd = wide.std(axis=1, ddof=0)
    assert np.allclose(sd, 1.0, atol=1e-9)
    assert not constant_mask(np.array([1e-10]), np.array([1.5e-9]))[0]


def test_constant_cross_section_becomes_zero():
    x = np.full((10, 2), 0.37)
    x[:, 1] = np.arange(10.0)
    z = winsorise_zscore_rows(x)
    assert np.allclose(z[:, 0], 0.0)
    assert np.isclose(z[:, 1].std(), 1.0)


def test_winsorisation_clips_at_the_percentiles():
    x = np.arange(101.0)[:, None]
    x[100, 0] = 1e6
    z = winsorise_zscore_rows(x, q=0.01)
    assert z[100, 0] == pytest.approx(z[99, 0])


def _old_composite(feat_df, weights, start, end):
    """The v3 per-date loop (raw values, median fill), as reference."""
    dates = feat_df.index.get_level_values("date")
    sub = feat_df.loc[(dates >= start) & (dates <= end), list(weights.index)]
    recs = []
    for d in sub.index.get_level_values("date").unique().sort_values():
        day = sub.xs(d, level="date")
        row = pd.Series(0.0, index=day.index)
        for f, w in weights.items():
            row += w * day[f].fillna(day[f].median())
        recs.append(row.rename(d))
    return pd.DataFrame(recs)


def test_raw_path_reproduces_the_v3_signal(panel):
    w = pd.Series({"big": 0.5, "tiny": -0.3, "fat": 0.2})
    ref = _old_composite(panel, w, "2015-01-01", "2015-12-31")
    new = generate_composite_signal(panel, w, "2015-01-01", "2015-12-31", standardise=False)
    a, b = ref.align(new, join="outer")
    assert (a.isna() == b.isna()).all().all()
    assert np.allclose(a.fillna(0).to_numpy(), b.fillna(0).to_numpy(), atol=1e-15)


def test_standardised_composite_weights_mean_what_they_say(panel):
    w = pd.Series({"big": 0.5, "tiny": 0.5})
    sig = generate_composite_signal(panel, w, "2015-01-01", "2015-12-31")
    zb = feature_signal_wide(panel, "big", "2015-01-01", "2015-12-31")
    zt = feature_signal_wide(panel, "tiny", "2015-01-01", "2015-12-31")
    # each term is in z units: neither feature dominates by its units
    assert 0.5 < (0.5 * zt).std(axis=1).mean() / (0.5 * zb).std(axis=1).mean() < 2.0
    assert np.allclose(sig.to_numpy(), (0.5 * zb + 0.5 * zt).to_numpy(), equal_nan=True)


def test_absent_names_stay_nan_and_missing_dates_null_the_composite(panel):
    dates = panel.index.get_level_values("date").unique()
    z = feature_signal_wide(panel, "big", "2015-01-01", "2015-12-31")
    assert z.loc[dates[0], "T39"] != z.loc[dates[0], "T39"]          # NaN: absent
    assert np.isfinite(z.loc[dates[2], "T03"])                       # present: median-filled
    sig = generate_composite_signal(panel, pd.Series({"big": 1.0, "fat": 1.0}),
                                    "2015-01-01", "2015-12-31")
    assert sig.loc[dates[7]].isna().all()
