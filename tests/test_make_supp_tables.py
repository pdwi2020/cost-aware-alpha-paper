"""Supplementary tables: captions follow the data, not typed counts."""

import pandas as pd
import pytest

from src.diagnostics.make_supp_tables import MODELS, fdr_selected_table, fdr_table, ic_matrix, pval

SPEC = {"fdr": {"q": 0.10, "n_samples": 20000, "block_length_days": 21}}


def _fdr_rows(track, p, bh, bhy):
    return pd.DataFrame({
        "track": track, "feature": ["f_one", "f_two", "f_three"], "n_days": [100, 100, 80],
        "ic_bar": [0.01, -0.02, 0.0], "t_stat": [1.0, -2.0, 0.0], "boot_p": p,
        "ci_low": [-0.01, -0.03, -0.01], "ci_high": [0.02, -0.01, 0.01],
        "bh_adj_p": p, "bh_rejected": bh, "bhy_adj_p": p, "bhy_rejected": bhy,
    })


def _fdr():
    return pd.concat([
        _fdr_rows("track_a", [0.30, 0.00004, 0.9], [False, True, False], [False, True, False]),
        _fdr_rows("track_b", [0.01, 0.5, 0.9], [True, False, False], [False, False, False]),
    ])


def test_fdr_caption_counts_come_from_the_data():
    tex = fdr_table(_fdr(), SPEC)
    assert "all 3 specified features" in tex
    assert "Track~A: 1 BH, 1 BHY; Track~B: 1 BH, 0 BHY" in tex
    assert "20,000 draws" in tex and "block length 21" in tex


def test_fdr_rows_ordered_by_track_a_p_and_marked():
    tex = fdr_table(_fdr(), SPEC)
    body = tex[tex.index(r"\midrule"):]
    assert body.index("f\\_two") < body.index("f\\_one") < body.index("f\\_three")
    two = next(line for line in body.splitlines() if line.startswith(r"\texttt{f\_two}"))
    assert r"$\ast\ast$" in two and r"$<\!0.001$" in two
    assert "—" not in tex and "---" not in tex


def test_fdr_rejects_mismatched_feature_sets():
    fdr = _fdr()
    fdr = fdr[~((fdr.track == "track_b") & (fdr.feature == "f_three"))]
    with pytest.raises(ValueError):
        fdr_table(fdr, SPEC)


def test_fdr_selected_lists_only_bh_rejections_by_track():
    tex = fdr_selected_table(_fdr(), SPEC)
    a = tex[tex.index("Track~A"):tex.index("Track~B (raw)")]
    b = tex[tex.index("Track~B (raw)"):]
    assert "1 of 3" in a and "f\\_two" in a and "f\\_one" not in a
    assert "1 of 3" in b and "f\\_one" in b and "f\\_two" not in b
    two = next(line for line in a.splitlines() if line.startswith(r"\texttt{f\_two}"))
    assert r"\checkmark" in two
    one = next(line for line in b.splitlines() if line.startswith(r"\texttt{f\_one}"))
    assert r"\checkmark" not in one
    assert tex.count("{") == tex.count("}")


def test_pval_format():
    assert pval(0.0004) == r"$<\!0.001$"
    assert pval(0.0123) == "0.012"
    assert pval(float("nan")) == "--"


def test_ic_matrix_caption_and_means():
    rows = []
    for track in ("track_a", "track_b"):
        for fold, v in ((2013, 0.01), (2014, 0.03)):
            rows.append({"track": track, "fold": fold, **{m: v for m in MODELS}})
    tex = ic_matrix(pd.DataFrame(rows), min_history=2, shrinkage=0.5)
    assert "2 walk-forward folds (2013--2014)" in tex
    assert "six models" in tex and "first two folds" in tex and "shrunk by 0.5" in tex
    assert tex.count(r" & Mean & $+0.020$") == 2


def test_ic_matrix_requires_every_model_column():
    with pytest.raises(KeyError):
        ic_matrix(pd.DataFrame({"track": ["track_a"], "fold": [2013]}), 2, 0.5)
