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


def _ic_folds():
    from src.diagnostics.make_supp_tables import SUMMARY_ROWS
    models = [m for m, _ in SUMMARY_ROWS if m != "mlp"]
    rows, mlp = [], []
    for track, shift in (("track_a", 0.0), ("track_b", -0.01)):
        for fold, base in ((2013, 0.01), (2014, 0.02), (2015, 0.03)):
            rows.append({"track": track, "fold": fold,
                         **{m: base + shift + 0.001 * i for i, m in enumerate(models)}})
            mlp.append({"track": track, "fold": fold, "mlp": base + shift - 0.02})
    return pd.DataFrame(rows), pd.DataFrame(mlp)


def test_ic_summary_bolds_best_regression_model_and_reports_fold_t():
    from src.diagnostics.make_supp_tables import ic_summary_table
    ic, mlp = _ic_folds()
    tex = ic_summary_table(ic, mlp)
    # lgbm has the largest offset among regression models; ensemble is larger
    # still but is not a candidate, and neither is the logistic classifier.
    lgbm = next(line for line in tex.splitlines() if line.startswith("LightGBM"))
    assert lgbm.count(r"\mathbf") == 2
    ens = next(line for line in tex.splitlines() if line.startswith("Ensemble"))
    assert r"\mathbf" not in ens
    # Track A ridge: mean 0.020, sd 0.010, t = 0.020 / (0.010 / sqrt 3) = 3.46.
    ridge = next(line for line in tex.splitlines() if line.startswith("Ridge"))
    assert "$+0.020 \\pm 0.010$ & $+3.46$" in ridge
    assert "below every linear and tree model on both tracks" in tex
    assert "3 walk-forward test folds (2013--2015)" in tex


def test_ic_summary_rejects_mismatched_folds():
    from src.diagnostics.make_supp_tables import ic_summary_table
    ic, mlp = _ic_folds()
    with pytest.raises(ValueError):
        ic_summary_table(ic, mlp[mlp.fold != 2015])


def test_cost_sweep_bolds_base_cell_and_summarises_from_data():
    from src.diagnostics.make_supp_tables import cost_sweep_table
    rows = []
    for track in ("track_a", "track_b"):
        for h in (1, 3, 10):
            for eta in (0.05, 0.10):
                for rebal in (1, 5):
                    rows.append({"track": track, "spread_bps": h, "impact_coeff": eta,
                                 "rebal_freq": rebal,
                                 "net_pnl_sharpe": 0.2 - 0.02 * h - eta + (0.5 if rebal == 1 else 0)})
    tex = cost_sweep_table(pd.DataFrame(rows))
    assert r"$\mathbf{+0.040}$" in tex          # h=3, eta=0.10, weekly
    assert "The 6 cells range from $-0.100$ to $+0.130$, and 4 are positive" in tex
    assert tex.count(r"\mathbf") == 1


def _pbo_variant(name, pbo, slope, sr, dsr, T, n_configs=54):
    return {"variant": name, "n_configs": n_configs, "n_paths": 12870, "pbo": pbo,
            "degradation_slope": slope,
            "deployed_dsr": {"dsr": dsr, "sr_ann": sr, "T": T}}


def test_pbo_variants_table_rows_in_order_with_thousands_braces():
    from src.diagnostics.make_supp_tables import pbo_variants_table
    path = {"n_blocks": 16,
            "variants": [_pbo_variant("selection_path_54", 0.341, -0.726, -0.048, 0.007, 2267),
                         _pbo_variant("selection_path_plus_costs", 0.199, -0.735, -0.048,
                                      0.002, 2267, 162)]}
    wf = {"variants": [_pbo_variant("fullis_2013_2021", 0.341, -0.726, -0.048, 0.007, 2267),
                       _pbo_variant("fullis_2014_2021", 0.282, -0.625, -0.086, 0.005, 2015),
                       _pbo_variant("selection_path_54_wf", 0.494, -0.693, -0.295, 0.001, 2015)]}
    tex = pbo_variants_table(path, wf)
    rows = [l for l in tex.splitlines() if l.endswith("\\\\") and "&" in l][1:]
    assert len(rows) == 4
    assert rows[0].startswith(
        "Full-window selection, 2013--2021 & full IS window & 2{,}267 & 54 & 0.341")
    assert rows[1].split(" & ")[3] == "162"
    assert rows[3].startswith("Walk-forward selection, 2014--2021 & prior years only & 2{,}015")
    assert "$-0.295$" in rows[3]
    assert r"$\binom{16}{8}=12{,}870$ splits of 16" in tex


def test_pbo_variants_table_rejects_a_missing_variant():
    import pytest
    from src.diagnostics.make_supp_tables import pbo_variants_table
    path = {"n_blocks": 16,
            "variants": [_pbo_variant("selection_path_54", 0.3, -0.7, 0.0, 0.0, 10)]}
    with pytest.raises(KeyError):
        pbo_variants_table(path, {"variants": []})


def test_brier_table_rows_and_count():
    from src.diagnostics.make_supp_tables import brier_table
    cal = pd.DataFrame({
        "model": ["climatology", "logistic_uncalibrated", "logistic_isotonic"],
        "brier": [0.25, 0.2474, 0.2479], "ece": [0.0007, 0.0024, 0.0092],
        "bss": [0.0, 0.0104, 0.0085], "n_obs": [852007] * 3, "base_rate": [0.49] * 3,
    })
    tex = brier_table(cal)
    assert r"$N=852{,}007$" in tex
    assert r"Logistic (uncalibrated) & $0.2474$ & $0.0024$ & $+0.010$ \\" in tex
    assert tex.count(r"\\") == 4


def test_ablation_table_rows_and_old_schema():
    from src.diagnostics.make_supp_tables import ABLATION_ROWS, ablation_table
    rows = [{"variant": k, "window": w, "n_features": 7 if k.startswith(("base", "bh")) else 30,
             "gross_sr": 0.1, "net_sr": -0.05, "cost_drag_bps": 170.0}
            for k, *_ in ABLATION_ROWS for w in ("is", "expl")]
    tex = ablation_table(pd.DataFrame(rows))
    assert "Remove FDR & 30~(All) & SHAP" in tex
    assert tex.count("$-0.050$") == 8 and "\\label{tab:ablation}" in tex
    with pytest.raises(KeyError, match="predates"):
        ablation_table(pd.DataFrame(rows).drop(columns="window"))


def test_subperiods_table_orders_years_then_full_window():
    from src.diagnostics.make_supp_tables import subperiods_table
    rows = [{"track": t, "period": p, "n_days": 250, "gross_sr": 0.1, "net_sr": -0.2,
             "cost_drag_bps": 180.0}
            for t in ("track_a", "track_b") for p in ("2022", "2023", "2024", "OOS (2022-24)")]
    tex = subperiods_table(pd.DataFrame(rows))
    body = [l for l in tex.splitlines() if l.startswith(("2022", "2023", "2024", "\\textbf"))]
    assert [l.split(" &")[0] for l in body] == ["2022", "2023", "2024", "\\textbf{2022--2024}"]
    with pytest.raises(ValueError, match="one full-window"):
        subperiods_table(pd.DataFrame(rows[:3] + rows[4:7]))


def test_attribution_table_lists_members_and_full_row():
    from src.diagnostics.make_supp_tables import attribution_table
    attr = pd.DataFrame([
        {"group": "full", "label": "Full", "mode": "full", "n_features": 2, "gross_sr": 0.16,
         "net_sr": -0.05, "cost_drag_bps": 170.0, "logo_contribution": float("nan")},
        {"group": "sector", "label": "Sector-crowding", "mode": "standalone", "n_features": 1,
         "gross_sr": 0.16, "net_sr": 0.04, "cost_drag_bps": 93.0, "logo_contribution": 0.156},
    ])
    tex = attribution_table(attr, {"sector": ["corr_XLE"]})
    assert "corr\\_XLE" in tex and "$+0.156$" in tex and "$\\mathbf{-0.050}$" in tex
    with pytest.raises(ValueError, match="full-book"):
        attribution_table(attr.iloc[1:], {"sector": ["corr_XLE"]})
