"""tools/gen_tab_r3.py: the walk-forward counts the text quotes."""

import itertools

import pandas as pd

from tools.gen_tab_r3 import BENCHMARK, OBJECTIVES, STRATEGY_ORDER, WINDOWS, wfopt_summary


def test_counts_from_a_synthetic_grid():
    rows, tests = [], []
    for s, w, (o, _) in itertools.product(STRATEGY_ORDER, WINDOWS, OBJECTIVES):
        sr = -0.5 if s == BENCHMARK else 0.1
        rows.append({"strategy": s, "window_months": w, "objective": o, "net_sharpe": sr})
        tests.append({"strategy": s, "window_months": w, "objective": o,
                      "p_romano_wolf": 0.01 if (s == "RSI" and w == 1) else 0.5})
    spa = {f"{w}m|{o}": (0.03 if w == 6 and o == "win_rate" else 0.4)
           for w, (o, _) in itertools.product(WINDOWS, OBJECTIVES)}
    out = wfopt_summary(pd.DataFrame(rows), pd.DataFrame(tests), {"spa_p": spa})
    assert out["wfopt.summary.n_columns"] == 12
    assert out["wfopt.summary.n_comparisons"] == 72
    assert out["wfopt.summary.n_rw_significant"] == 4      # RSI, W=1, four objectives
    assert out["wfopt.summary.n_spa_below"] == 1
    assert out["wfopt.summary.n_caval_last"] == 12
    assert out["wfopt.summary.caval_max_net_sharpe"] == -0.5
