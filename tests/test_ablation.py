"""src/backtest/run_ablation.py: the 2x2 design and the reproduction gate."""

import pytest

from src.backtest.run_ablation import VARIANTS, WINDOWS, check_reproduces


def test_variants_are_the_full_two_by_two():
    cells = {(rule, weighting) for _, _, rule, weighting in VARIANTS}
    assert cells == {("bh", "shap"), ("bh", "equal"), ("all", "shap"), ("all", "equal")}
    assert VARIANTS[0][0] == "baseline" and VARIANTS[0][2:] == ("bh", "shap")


def test_windows_are_in_sample_and_exploratory():
    assert [w[0] for w in WINDOWS] == ["is", "expl"]
    assert WINDOWS[1][1:3] == ("2022-01-01", "2024-12-31")


def test_reproduction_gate():
    check_reproduces("is", -0.0480, -0.0482)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        check_reproduces("is", -0.040, -0.048)
    with pytest.raises(RuntimeError, match="missing"):
        check_reproduces("expl", -0.9, None)
