"""tests/test_model_evaluation.py: model IC is the paper's daily cross-sectional IC,
and the ensemble never sees the fold it is scored on.

Until 2026-12-08 the walk-forward suite scored models with one Spearman
correlation pooled over a whole test year, and weighted its ensemble by each
model's |IC| on that same test year. These tests pin the replacement: the mean
over dates of the per-date Spearman correlation, and ensemble weights from
earlier folds' ICs only (embargoed by the 5-day target horizon).

    python3 -m pytest tests/test_model_evaluation.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.model_suite import (  # noqa: E402
    ENSEMBLE_MIN_HISTORY, ModelSuite, daily_ic, ensemble_weights, make_fold_dates,
    per_date_zscore)
sys.path.insert(0, str(ROOT / "tests"))
from test_checkpoint_resume import TINY_CFG, panel  # noqa: E402,F401  (shared tiny panel)
import yaml  # noqa: E402


def test_daily_ic_is_the_mean_of_per_date_spearman():
    rng = np.random.default_rng(0)
    dates = np.repeat(pd.bdate_range("2020-01-01", periods=30), 40)
    y = rng.normal(size=len(dates))
    p = 0.3 * y + rng.normal(size=len(dates)) + np.repeat(rng.normal(0, 5, 30), 40)
    ref = np.mean([spearmanr(p[dates == d], y[dates == d]).statistic for d in np.unique(dates)])
    assert daily_ic(p, y, dates) == pytest.approx(ref, abs=1e-12)


def test_daily_ic_ignores_time_series_variation_that_pooling_rewards():
    # Predictions and target share a common daily level but are unrelated across names.
    rng = np.random.default_rng(1)
    dates = np.repeat(np.arange(200), 30)
    level = np.repeat(rng.normal(0, 1, 200), 30)
    p = level + rng.normal(0, 0.1, len(dates))
    y = level + rng.normal(0, 0.1, len(dates))
    pooled = spearmanr(p, y).statistic
    assert pooled > 0.9
    assert abs(daily_ic(p, y, dates)) < 0.05


def test_daily_ic_skips_thin_and_constant_dates():
    dates = np.array([0] * 5 + [1] * 20)
    p = np.r_[np.arange(5.0), np.full(20, 1.0)]
    assert np.isnan(daily_ic(p, np.arange(25.0), dates))


def test_per_date_zscore():
    s = pd.Series([1.0, 2.0, 3.0, 5.0, 5.0])
    z = per_date_zscore(s, [0, 0, 0, 1, 1])
    assert z.iloc[:3].mean() == pytest.approx(0) and z.iloc[:3].std(ddof=0) == pytest.approx(1)
    assert (z.iloc[3:] == 0).all()


def test_ensemble_weights_use_history_only():
    models = ["a", "b", "c"]
    assert ensemble_weights([], models) == pytest.approx({m: 1 / 3 for m in models})
    w = ensemble_weights([{"a": 0.1, "b": 0.0, "c": -0.1}] * ENSEMBLE_MIN_HISTORY, models)
    assert w["a"] > w["b"] == w["c"] > 0 and sum(w.values()) == pytest.approx(1)


@pytest.fixture()
def cfg_path(tmp_path):
    p = tmp_path / "models.yaml"
    p.write_text(yaml.safe_dump(TINY_CFG))
    return str(p)


def test_a_folds_own_targets_do_not_move_its_ensemble_weights(panel, cfg_path):  # noqa: F811
    X, y = panel
    folds = make_fold_dates(warmup_end_year=2012, test_end_year=2015)
    base = ModelSuite(config_path=cfg_path)
    base.fit_all_folds(X, y, folds)
    shocked_y = y.copy()
    d = y.index.get_level_values("date")
    shocked_y[d.year == 2015] = np.random.default_rng(9).normal(size=(d.year == 2015).sum())
    other = ModelSuite(config_path=cfg_path)
    other.fit_all_folds(X, shocked_y, folds)
    pd.testing.assert_series_equal(base.ensemble_weights_.loc["2015"],
                                   other.ensemble_weights_.loc["2015"])
    assert (base.ensemble_weights_.loc["2013"] == base.ensemble_weights_.loc["2014"]).all()


def test_predictions_cover_every_test_row(panel, cfg_path):  # noqa: F811
    X, y = panel
    folds = make_fold_dates(warmup_end_year=2012, test_end_year=2014)
    suite = ModelSuite(config_path=cfg_path)
    out = suite.fit_all_folds(X, y, folds)
    pr = suite.predictions_
    assert set(pr["fold"]) == {"2013", "2014"}
    assert {"y", "ridge", "lgbm", "logistic", "ensemble"} <= set(pr.columns)
    for fid in ("2013", "2014"):
        sub = pr[pr["fold"] == fid]
        dts = sub.index.get_level_values("date")
        assert out.loc[fid, "ridge"] == pytest.approx(daily_ic(sub["ridge"], sub["y"], dts), abs=1e-6)
        assert out.loc[fid, "ensemble"] == pytest.approx(daily_ic(sub["ensemble"], sub["y"], dts),
                                                         abs=1e-6)
