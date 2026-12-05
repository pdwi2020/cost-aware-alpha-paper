"""tests/test_checkpoint_resume.py: an interrupted, resumed run equals an uninterrupted one.

Tiny synthetic walk-forward (3 folds, real feature names, small model grids).

    python3 -m pytest tests/test_checkpoint_resume.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.checkpoint import Checkpoints  # noqa: E402
from src.features.feature_spec import ADDED_INTERACTIONS, KEPT_FEATURES  # noqa: E402
from src.models.model_suite import ModelSuite, make_fold_dates  # noqa: E402

TINY_CFG = {
    "logistic": {"C_values": [1.0], "penalty": "l2", "max_iter": 200},
    "ridge": {"alpha_values": [1.0]},
    "lasso": {"alpha_values": [0.001], "adaptive_thresholding": True},
    "random_forest": {"n_estimators": 10, "max_depth_values": [3], "min_samples_leaf_values": [50]},
    "xgboost": {"max_depth_values": [3], "eta_values": [0.1], "subsample": 0.8,
                "colsample_bytree": 0.7, "n_estimators": 20, "early_stopping_rounds": 5},
    "lightgbm": {"num_leaves_values": [15], "learning_rate_values": [0.1], "n_estimators": 20},
}


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2012-01-02", "2015-12-31")
    tickers = [f"T{i:02d}" for i in range(25)]
    idx = pd.MultiIndex.from_product([tickers, dates], names=["ticker", "date"])
    cols = list(KEPT_FEATURES) + list(ADDED_INTERACTIONS)
    X = pd.DataFrame(rng.normal(size=(len(idx), len(cols))), index=idx, columns=cols)
    y = pd.Series(0.3 * X[cols[0]].to_numpy() + rng.normal(size=len(idx)), index=idx)
    return X, y


@pytest.fixture()
def cfg_path(tmp_path):
    p = tmp_path / "models.yaml"
    p.write_text(yaml.safe_dump(TINY_CFG))
    return str(p)


def _folds():
    return make_fold_dates(warmup_end_year=2012, test_end_year=2015)


def test_interrupted_then_resumed_run_equals_uninterrupted(panel, cfg_path, tmp_path, monkeypatch):
    X, y = panel
    baseline = ModelSuite(config_path=cfg_path).fit_all_folds(X, y, _folds())
    assert len(baseline) == 3

    ckpt = Checkpoints(tmp_path / "ckpt", stamp="panel-v1")
    real_fit = ModelSuite.fit_fold
    calls = []

    def dying_fit(self, *a, **k):
        calls.append(a[-1])
        if len(calls) == 2:
            raise KeyboardInterrupt("interrupted after the first fold")
        return real_fit(self, *a, **k)

    monkeypatch.setattr(ModelSuite, "fit_fold", dying_fit)
    with pytest.raises(KeyboardInterrupt):
        ModelSuite(config_path=cfg_path).fit_all_folds(X, y, _folds(), checkpoints=ckpt, unit_prefix="a_")
    assert ckpt.load_json("a_2013") is not None and ckpt.load_json("a_2014") is None

    calls.clear()
    monkeypatch.setattr(ModelSuite, "fit_fold", lambda self, *a, **k: (calls.append(a[-1]), real_fit(self, *a, **k))[1])
    resumed = ModelSuite(config_path=cfg_path).fit_all_folds(X, y, _folds(), checkpoints=ckpt, unit_prefix="a_")

    assert calls == ["2014", "2015"], "the finished fold must not be refitted"
    pd.testing.assert_frame_equal(resumed, baseline, check_exact=True)


def test_checkpoint_from_another_panel_is_not_reused(tmp_path):
    old = Checkpoints(tmp_path, stamp="panel-v1")
    old.save_json("a_2013", {"ridge": 0.5})
    assert Checkpoints(tmp_path, stamp="panel-v1").load_json("a_2013") == {"ridge": 0.5}
    assert Checkpoints(tmp_path, stamp="panel-v2").load_json("a_2013") is None


def test_unit_without_sidecar_is_treated_as_unfinished(tmp_path):
    c = Checkpoints(tmp_path, stamp="s")
    c.save_json("u", {"x": 1})
    (tmp_path / "u.ok").unlink()
    assert c.load_json("u") is None


def test_frame_round_trip_is_exact(tmp_path):
    c = Checkpoints(tmp_path, stamp="s")
    f = pd.DataFrame({"net_pnl": np.random.default_rng(0).normal(size=5)},
                     index=pd.bdate_range("2020-01-01", periods=5, name="date"))
    c.save_frame("k", f)
    pd.testing.assert_frame_equal(c.load_frame("k"), f, check_exact=True, check_freq=False)
