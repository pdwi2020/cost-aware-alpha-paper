"""Tests for tools/gen_tab_r3.py on synthetic stage outputs."""

from __future__ import annotations

import itertools
import re

import numpy as np
import pandas as pd

from tools.gen_tab_r3 import (
    LAG_INPUTS, MODEL_LABELS, OBJECTIVES, STRATEGY_ORDER, WINDOWS,
    lag_table, predictive_table, wfopt_detail_table, wfopt_sharpe_table,
)


def _wfopt_inputs():
    rng = np.random.default_rng(0)
    rows = []
    for s, w, (o, _) in itertools.product(STRATEGY_ORDER, WINDOWS, OBJECTIVES):
        rows.append({"strategy": s, "window_months": w, "objective": o,
                     "net_sharpe": rng.normal(), "cum_net_return_pct": rng.normal(0, 20),
                     "win_rate": 0.5, "sortino": rng.normal(), "max_dd_pct": 30.0,
                     "calmar": -0.1, "annual_turnover": 40.0, "pct_windows_positive": 0.5,
                     "pct_windows_switching": 0.6, "rank_persistence": 0.05,
                     "n_trials_per_window": 12, "n_windows": {1: 132, 2: 66, 6: 22}[w]})
    metrics = pd.DataFrame(rows)
    # RSI beats CAVAL significantly in exactly one cell
    tests = pd.DataFrame([{"strategy": s, "window_months": w, "objective": o,
                           "sr_diff_vs_bench": 0.1,
                           "p_romano_wolf": 0.01 if (s, w, o) == ("RSI", 6, "sharpe") else 0.5}
                          for s, w, (o, _) in itertools.product(STRATEGY_ORDER[:-1], WINDOWS,
                                                                 OBJECTIVES)])
    summary = {"span": ["2014-07-01", "2025-06-30"], "n_boot": 2000, "boot_block": 10,
               "spa_p": {f"{w}m|{o}": 0.3 for w in WINDOWS for o, _ in OBJECTIVES},
               "kendall_tau": {f"{w}m": {"a~b": 0.5, "c~d": 0.1} for w in WINDOWS}}
    return metrics, tests, summary


def _balanced(tex: str) -> bool:
    body = re.sub(r"\\[{}]", "", tex)
    return body.count("{") == body.count("}")


def _no_bare_percent(tex: str) -> bool:
    lines = [ln for ln in tex.splitlines() if not ln.startswith("%")]
    return not any(re.search(r"(?<!\\)%", ln) for ln in lines)


def test_wfopt_table_marks_and_counts():
    metrics, tests, summary = _wfopt_inputs()
    tex = wfopt_sharpe_table(metrics, tests, summary)
    assert _balanced(tex) and _no_bare_percent(tex)
    flat = " ".join(tex.split())
    body = [ln for ln in tex.splitlines() if ln.split(" & ")[0] in STRATEGY_ORDER
            or ln.startswith("\\textbf{CAVAL}")]
    assert len(body) == len(STRATEGY_ORDER)
    assert sum(ln.count("^{\\ast}") for ln in body) == 1
    assert "^{\\ast}" in next(ln for ln in body if ln.startswith("RSI"))
    assert "(1 of 72 cells)" in flat
    assert "(0 of 12 below 0.05)" in flat
    assert "132, 66 and 22 evaluation windows" in flat
    assert "July 2014 to June 2025" in flat
    assert tex.count("\\multicolumn{4}{c}{$+0.30$}") == 3      # mean of 0.5 and 0.1
    for col in range(12):                                     # one bold cell per column
        w, (o, _) = WINDOWS[col // 4], OBJECTIVES[col % 4]
        best = metrics[(metrics.window_months == w) & (metrics.objective == o)].net_sharpe.max()
        assert f"$\\mathbf{{{best:+.2f}" in tex


def test_wfopt_detail_has_every_strategy_and_window():
    metrics, _, _ = _wfopt_inputs()
    tex = wfopt_detail_table(metrics)
    assert _balanced(tex) and _no_bare_percent(tex)
    rows = [ln for ln in tex.splitlines() if ln.startswith("\\quad")]
    assert len(rows) == len(STRATEGY_ORDER) * len(WINDOWS)
    assert all(ln.count("&") == 10 for ln in rows)


def _pred_inputs():
    models = [m for m, _ in MODEL_LABELS]
    pooled = pd.DataFrame([{"track": t, "model": m, "daily_ic": 0.01, "r2_oos": -0.001,
                            "r2_xs": 0.0005, "rmse": 0.05, "mae": 0.03, "accuracy": 0.51,
                            "f1": 0.5, "mcc": 0.02, "auc": 0.52, "n_obs": 10}
                           for t in ("track_a", "track_b") for m in models])
    books = pd.DataFrame([{"track": t, "model": m, "year": y, "net_sharpe": -0.5}
                          for t in ("track_a", "track_b") for m in models for y in (0, 2013)])
    tests = pd.DataFrame(
        [{"track": t, "test": "dm_mse", "model_a": "ridge", "model_b": "rf", "p": 0.01}
         for t in ("track_a", "track_b")]
        + [{"track": t, "test": "ic_diff", "model_a": "ridge", "model_b": "rf", "p": 0.2}
           for t in ("track_a", "track_b")])
    avse = {"track_a.daily_ic": {"rho": 0.3, "p": 0.04, "n": 63}}
    return pooled, books, tests, avse


def test_predictive_table_rows_and_notes():
    pooled, books, tests, avse = _pred_inputs()
    tex = predictive_table(pooled, books, tests, avse, n_folds=9)
    assert _balanced(tex) and _no_bare_percent(tex)
    rows = [ln for ln in tex.splitlines() if ln.startswith("\\quad")]
    assert len(rows) == 2 * len(MODEL_LABELS)
    assert all(ln.count("&") == 10 for ln in rows)
    logistic = next(ln for ln in rows if "Logistic" in ln)
    assert logistic.count("--") == 4                           # no regression metrics
    assert "in 1 of 1 regressor pairs" in " ".join(tex.split())
    assert "in 0 of 1 model pairs" in " ".join(tex.split())
    assert "; ." not in tex and "model pairs." in tex     # track B has no rho entry
    flat = " ".join(tex.split())
    assert "$n=63$" in flat and "9 test folds" in flat


def test_lag_table_rows():
    rows = []
    for t in ("track_a", "track_b"):
        for i in LAG_INPUTS:
            for m in ("ridge", "lgbm"):
                rows.append({"track": t, "model": f"{m}_{i}", "daily_ic": 0.002,
                             "r2_xs": 0.0001})
    pooled = pd.DataFrame(rows)
    books = pooled[["track", "model"]].assign(year=0, net_sharpe=-1.0)
    tests = pd.DataFrame([{"track": t, "model": m, "inputs": i, "p": 0.0004}
                          for t in ("track_a", "track_b") for m in ("ridge", "lgbm")
                          for i in LAG_INPUTS[1:]])
    tex = lag_table(pooled, books, tests, {}, {})
    assert _balanced(tex) and _no_bare_percent(tex)
    body = [ln for ln in tex.splitlines() if ln.startswith("\\quad")]
    assert len(body) == 2 * len(LAG_INPUTS)
    assert all(ln.count("&") == 8 for ln in body)
    assert tex.count("$<0.001$") == 2 * 2 * (len(LAG_INPUTS) - 1)
    assert "$L=30$ (150)" in tex
