"""tests/test_predictive_metrics.py: Reviewer 3's predictive metrics on cases with known answers.

    python3 -m pytest tests/test_predictive_metrics.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models import run_predictive_metrics as pm  # noqa: E402


def test_regression_metrics_known_values():
    y = np.array([1.0, -1.0, 2.0, -2.0])
    dates = np.array([0, 0, 1, 1])
    m = pm.regression_metrics(y, np.zeros(4), dates)
    assert m["r2_oos"] == pytest.approx(0.0)
    assert m["rmse"] == pytest.approx(np.sqrt(2.5)) and m["mae"] == pytest.approx(1.5)
    m = pm.regression_metrics(y, y + 10.0, dates)            # right ranks, wrong level
    assert m["r2_xs"] == pytest.approx(1.0) and m["r2_oos"] < -10


def test_classification_metrics_known_values():
    y = np.array([0.5, -0.5, 0.2, -0.1])
    perfect = pm.classification_metrics(y, y, 0.0)
    assert perfect == pytest.approx({"accuracy": 1.0, "f1": 1.0, "mcc": 1.0, "auc": 1.0})
    flipped = pm.classification_metrics(y, -y, 0.0)
    assert flipped["mcc"] == pytest.approx(-1.0) and flipped["auc"] == pytest.approx(0.0)
    assert pm.classification_metrics(y, np.array([0.9, 0.1, 0.8, 0.2]), 0.5)["accuracy"] == 1.0


def test_hac_test_on_noise_and_on_a_shift():
    rng = np.random.default_rng(0)
    t0, p0 = pm.hac_mean_test(rng.normal(0, 1, 5000))
    assert p0 > 0.01
    t1, p1 = pm.hac_mean_test(rng.normal(0.2, 1, 5000))
    assert t1 > 5 and p1 < 1e-6


@pytest.fixture(scope="module")
def preds():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2015-01-01", periods=120)
    tickers = [f"T{i}" for i in range(50)]
    idx = pd.MultiIndex.from_product([tickers, dates], names=["ticker", "date"])
    y = rng.normal(0, 0.02, len(idx))
    df = pd.DataFrame({"y": y}, index=idx)
    for m in pm.REGRESSORS:
        df[m] = 0.5 * y + rng.normal(0, 0.02, len(idx)) if m == "ridge" else rng.normal(0, 0.02, len(idx))
    df["logistic"] = 1 / (1 + np.exp(-50 * df["ridge"]))
    df["ensemble"] = df["ridge"]
    return df


def test_model_tests_find_the_informative_model(preds):
    t = pm.model_tests(preds)
    dm = t[(t.test == "dm_mse") & (t.model_a == "ridge") & (t.model_b == "lasso")].iloc[0]
    assert dm.mean_diff < 0 and dm.p < 1e-3                  # ridge has the lower loss
    ic = t[(t.test == "ic_diff") & (t.model_a == "ridge") & (t.model_b == "rf")].iloc[0]
    assert ic.mean_diff > 0 and ic.p < 1e-3
    same = t[(t.test == "ic_diff") & (t.model_a == "logistic") & (t.model_b == "ensemble")].iloc[0]
    assert abs(same.mean_diff) < 1e-12                       # monotone transform: same ranks


def test_score_frame_applies_the_right_threshold(preds):
    s_log = pm.score_frame(preds, "logistic")
    s_ridge = pm.score_frame(preds, "ridge")
    assert s_log["accuracy"] == pytest.approx(s_ridge["accuracy"])   # p > 0.5 iff ridge > 0
    assert "r2_xs" in s_ridge and "r2_xs" not in s_log


def test_accuracy_vs_economics_rank_correlation():
    by_fold = pd.DataFrame({"track": "track_a", "model": list("abcdef"), "fold": "2015",
                            "daily_ic": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
                            "r2_xs": np.nan, "r2_oos": np.nan, "auc": np.nan})
    books = pd.DataFrame({"track": "track_a", "model": list("abcdef"), "year": 2015,
                          "net_sharpe": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]})
    out = pm.accuracy_vs_economics(by_fold, books)
    assert out["track_a.daily_ic"]["rho"] == pytest.approx(1.0)
    assert "track_a.r2_xs" not in out
