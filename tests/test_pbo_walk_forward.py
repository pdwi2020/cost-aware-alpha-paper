"""tests/test_pbo_walk_forward.py: no year-k data in year-k selection (R1-7a).

Synthetic inputs only; no data files.

    python3 -m pytest tests/test_pbo_walk_forward.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest.generate_signals import generate_composite_signal  # noqa: E402
from src.fdr import run_pbo_selection_path_wf as wf  # noqa: E402


@pytest.fixture(scope="module")
def daily_ic():
    """Three years of daily ICs for four features (two with a real mean)."""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2013-01-01", "2015-12-31")
    data = {
        "strong_neg": rng.normal(-0.05, 0.05, len(idx)),
        "strong_pos": rng.normal(0.04, 0.05, len(idx)),
        "noise_a": rng.normal(0.0, 0.05, len(idx)),
        "noise_b": rng.normal(0.0, 0.05, len(idx)),
    }
    return pd.DataFrame(data, index=idx)


def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.equals(b)


class TestIcHistory:

    def test_only_dates_before_the_year_less_the_embargo(self, daily_ic):
        h = wf.ic_history(daily_ic, 2015, embargo_days=5)
        assert h.index.max() < pd.Timestamp("2015-01-01")
        prior = daily_ic.loc[daily_ic.index < "2015-01-01"]
        assert len(h) == len(prior) - 5
        assert h.index[-1] == prior.index[-6]

    def test_zero_embargo_keeps_all_prior_dates(self, daily_ic):
        h = wf.ic_history(daily_ic, 2015, embargo_days=0)
        assert h.index[-1] == daily_ic.loc[daily_ic.index < "2015-01-01"].index[-1]


class TestSelectionUsesNoYearKData:

    def test_perturbing_year_k_and_later_changes_nothing(self, daily_ic):
        base = wf.selection_as_of(daily_ic, 2015)
        shocked = daily_ic.copy()
        shocked.loc[shocked.index >= "2015-01-01"] = 99.0
        assert _same(base, wf.selection_as_of(shocked, 2015))

    def test_perturbing_the_embargoed_tail_changes_nothing(self, daily_ic):
        base = wf.selection_as_of(daily_ic, 2015, embargo_days=5)
        prior = daily_ic.loc[daily_ic.index < "2015-01-01"]
        shocked = daily_ic.copy()
        shocked.loc[prior.index[-5:]] = -99.0
        assert _same(base, wf.selection_as_of(shocked, 2015, embargo_days=5))

    def test_prior_data_does_matter(self, daily_ic):
        base = wf.selection_as_of(daily_ic, 2015)
        shocked = daily_ic.copy()
        shocked.loc[shocked.index < "2014-06-01", "noise_a"] = 0.5
        assert not _same(base, wf.selection_as_of(shocked, 2015))

    def test_real_signals_are_found_and_noise_is_not(self, daily_ic):
        s = wf.selection_as_of(daily_ic, 2015).set_index("feature")
        assert s.loc["strong_neg", "bh_rejected"] and s.loc["strong_pos", "bh_rejected"]
        assert not s.loc["noise_a", "bh_rejected"]
        assert s.loc["strong_neg", "ic_bar"] < 0 < s.loc["strong_pos", "ic_bar"]

    def test_family_size_counts_features_with_undefined_ic(self, daily_ic):
        d = daily_ic.copy()
        d["dead"] = np.nan
        s = wf.selection_as_of(d, 2015).set_index("feature")
        assert len(s) == 5
        assert not s.loc["dead", "bh_rejected"] and np.isnan(s.loc["dead", "boot_p"])


class TestShapAsOf:

    def test_only_folds_before_the_year(self):
        sh = pd.DataFrame({
            "fold": ["2013", "2013", "2014", "2015", "2015"],
            "track": ["track_a"] * 5,
            "model": ["xgb", "lgbm", "xgb", "xgb", "lgbm"],
            "feature": ["a"] * 5,
            "mean_abs_shap": [1.0, 3.0, 5.0, 100.0, 100.0],
        })
        assert wf.shap_as_of(sh, "track_a", 2015)["a"] == pytest.approx(3.0)
        assert wf.shap_as_of(sh, "track_a", 2014)["a"] == pytest.approx(2.0)
        assert wf.shap_as_of(sh, "track_a", 2013).empty

    def test_other_track_ignored(self):
        sh = pd.DataFrame({"fold": ["2013", "2013"], "track": ["track_a", "track_b"],
                           "model": ["xgb"] * 2, "feature": ["a"] * 2,
                           "mean_abs_shap": [1.0, 9.0]})
        assert wf.shap_as_of(sh, "track_a", 2014)["a"] == 1.0


@pytest.fixture(scope="module")
def panel():
    """Tiny (ticker, date) panel with a missing value and a late-listed name."""
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2014-12-15", "2015-01-30")
    tickers = list("ABCDEFGHIJKL")
    rows = []
    for t in tickers:
        for d in dates:
            if t == "L" and d < pd.Timestamp("2015-01-10"):
                continue
            rows.append((t, d, *rng.normal(size=3)))
    df = pd.DataFrame(rows, columns=["ticker", "date", "f1", "f2", "f3"])
    df.loc[(df.ticker == "C") & (df.date == "2015-01-05"), "f1"] = np.nan
    df.loc[df.date == "2015-01-12", "f3"] = np.nan        # whole cross-section missing
    return df.set_index(["ticker", "date"]).sort_index()


class TestSignalAssembly:

    def test_cube_matches_the_deployed_composite_signal(self, panel):
        w = pd.Series({"f1": 0.5, "f2": -0.3, "f3": 0.2})
        ref = generate_composite_signal(panel, w, "2014-12-15", "2015-01-30")
        cube = wf.build_feature_cube(panel, list(w.index), "2014-12-15", "2015-01-30")
        dates = next(iter(cube.values())).index
        mine, flat = wf.composite_signal(cube, {2014: w, 2015: w}, dates)
        assert len(flat) == 0
        a, b = ref.align(mine, join="outer")
        assert (a.isna() == b.isna()).all().all()
        assert np.allclose(a.fillna(0).values, b.fillna(0).values, atol=1e-12)
        # the all-missing day nulls the composite exactly as in deployment
        assert mine.loc["2015-01-12"].isna().all()

    def test_each_date_uses_only_its_own_years_weights(self, panel):
        wa = pd.Series({"f1": 1.0})
        wb = pd.Series({"f2": 1.0})
        cube = wf.build_feature_cube(panel, ["f1", "f2"], "2014-12-15", "2015-01-30")
        dates = next(iter(cube.values())).index
        sig, _ = wf.composite_signal(cube, {2014: wa, 2015: wb}, dates)
        d14, d15 = pd.Timestamp("2014-12-22"), pd.Timestamp("2015-01-20")
        assert np.allclose(sig.loc[d14].dropna(), cube["f1"].loc[d14].dropna())
        assert np.allclose(sig.loc[d15].dropna(), cube["f2"].loc[d15].dropna())

    def test_empty_selection_year_is_returned_as_flat_dates(self, panel):
        cube = wf.build_feature_cube(panel, ["f1"], "2014-12-15", "2015-01-30")
        dates = next(iter(cube.values())).index
        sig, flat = wf.composite_signal(cube, {2014: pd.Series({"f1": 1.0}),
                                               2015: pd.Series(dtype=float)}, dates)
        assert sig.index.equals(dates)
        assert flat.equals(dates[dates.year == 2015])
        assert sig.loc[flat].isna().all().all()
        assert sig.loc[dates.year == 2014].notna().any().any()


def test_year_weights_use_only_the_supplied_year_tables(daily_ic):
    fdr_k = wf.selection_as_of(daily_ic, 2015)
    shap_k = pd.Series({"strong_neg": 2.0, "strong_pos": 1.0, "noise_a": 0.5, "noise_b": 0.5})
    w = wf.year_weights("bh", "shap", fdr_k, shap_k)
    assert w.abs().sum() == pytest.approx(1.0)
    assert w["strong_neg"] < 0 < w["strong_pos"]
    assert set(w.index) <= {"strong_neg", "strong_pos", "noise_a", "noise_b"}
