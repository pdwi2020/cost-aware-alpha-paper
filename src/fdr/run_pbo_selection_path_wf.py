"""Walk-forward selection path for the PBO analysis (R1 point 7a).

Why this exists
---------------
``run_pbo_selection_path.py`` builds each of the 54 candidate books with the
selection rules (BH/BHY rejections, IC signs and magnitudes, top-k ranking) and
the SHAP weights estimated on the FULL 2013-2021 window. Algorithm 1 of the paper
says folds are "train <= year k, test year k", so the full-window estimate lets
every CSCV split's in-sample half contain information from its out-of-sample
half. The reported PBO (0.458) is therefore a lower bound.

This module removes that look-ahead from the books themselves. For each
configuration (rule x weighting x rebalance) and each test year k = 2014..2021:

    * the daily IC series used for IC signs, IC weights, top-k ranking and the
      stationary-bootstrap BH/BHY tests only contains dates up to the end of
      year k-1, less ``EMBARGO_DAYS`` trading days (the 5-day forward target of
      the last days is not yet realised on 31 December);
    * the SHAP weights average only the walk-forward folds < k;
    * the resulting weights are applied to the signal of year k only.

The yearly signals are concatenated into ONE continuous book (one simulator run,
so positions, turnover and costs carry across year boundaries), and the same
CSCV is run on the 54 resulting daily net-return series.

Three CSCV variants are reported so that the effect of the look-ahead is isolated
from the effect of the shorter window (2013 has no earlier data to learn from):

    fullis_2013_2021   constant full-IS selection, 2013-2021   (old; = reported 0.458)
    fullis_2014_2021   constant full-IS selection, 2014-2021   (like-for-like)
    wf_2014_2021       walk-forward selection,      2014-2021   (this module)

Not done: re-selecting inside each of the 12,870 CSCV splits (the strongest form;
see the cost estimate in the step report).

Outputs
-------
    data/processed/pbo_selection_path_wf.parquet          per-split lambda / Sharpes
    data/processed/pbo_selection_path_wf_summary.parquet  per-variant summary
    data/processed/pbo_selection_path_wf_returns.parquet  daily returns, 3 x 54 columns
    data/processed/pbo_selection_path_wf_selection.parquet  per-year selection audit
    results/staging/pbo_selection_path_wf.json
    manifest keys pbo_selection_path.track_a.{fullis_2013_2021,fullis_2014_2021,
        selection_path_54_wf}.{pbo,degradation_slope,deployed_dsr,...}

Run
---
    nohup python3 -u src/fdr/run_pbo_selection_path_wf.py \\
        > results/staging/pbo_selection_path_wf.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest
from src.fdr import run_pbo_selection_path as sp
from src.fdr.bh_correction import benjamini_hochberg, bhy_procedure
from src.fdr.dsr import deflated_sharpe
from src.fdr.run_fdr import FDR_Q, stationary_bootstrap_pvalue
from src.fdr.run_pbo_deployed import cscv_pbo, degradation_slope

TRACK = "track_a"
EMBARGO_DAYS = 5          # = the forward horizon of the target
WF_FIRST_YEAR = 2014      # first test year with a full prior year of IC history
WF_LAST_YEAR = 2021
N_BLOCKS = sp.N_BLOCKS

OUT_PATHS = ROOT / "data" / "processed" / "pbo_selection_path_wf.parquet"
OUT_SUMMARY = ROOT / "data" / "processed" / "pbo_selection_path_wf_summary.parquet"
OUT_RETURNS = ROOT / "data" / "processed" / "pbo_selection_path_wf_returns.parquet"
OUT_SELECTION = ROOT / "data" / "processed" / "pbo_selection_path_wf_selection.parquet"
OUT_JSON = ROOT / "results" / "staging" / "pbo_selection_path_wf.json"


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Selection as of the start of year k (pure functions, unit-tested)
# ---------------------------------------------------------------------------

def ic_history(daily_ic: pd.DataFrame, year: int, embargo_days: int = EMBARGO_DAYS) -> pd.DataFrame:
    """Rows of the daily IC matrix that are known on 1 January of ``year``.

    Dates before ``year`` only, with the last ``embargo_days`` dates dropped: the
    IC on date t uses a target that runs to t+5, so the last five ICs of the prior
    year are not observable on its last day.
    """
    prior = daily_ic.loc[daily_ic.index < pd.Timestamp(year=year, month=1, day=1)]
    return prior.iloc[:-embargo_days] if embargo_days > 0 else prior


def selection_as_of(daily_ic: pd.DataFrame, year: int,
                    embargo_days: int = EMBARGO_DAYS, q: float = FDR_Q) -> pd.DataFrame:
    """Per-feature FDR table (ic_bar, boot_p, BH/BHY rejection) from data before ``year``.

    Same estimator and same family size (every feature, including those whose IC
    is undefined) as the main FDR stage; the schema matches ``fdr_results``
    restricted to the columns the selection path reads.
    """
    hist = ic_history(daily_ic, year, embargo_days)
    stats = {f: stationary_bootstrap_pvalue(hist[f]) for f in hist.columns}
    feats = list(stats)
    p = np.array([stats[f]["boot_p"] for f in feats], dtype=float)
    bh, _ = benjamini_hochberg(p, q=q)
    bhy, _ = bhy_procedure(p, q=q)
    return pd.DataFrame({
        "feature": feats,
        "ic_bar": [stats[f]["ic_bar"] for f in feats],
        "boot_p": p,
        "n_days": [stats[f]["n_days"] for f in feats],
        "bh_rejected": bh,
        "bhy_rejected": bhy,
    })


def shap_as_of(shap_by_fold: pd.DataFrame, track: str, year: int) -> pd.Series:
    """Mean |SHAP| per feature over walk-forward folds strictly before ``year``."""
    sub = shap_by_fold.loc[(shap_by_fold["track"] == track)
                           & (shap_by_fold["fold"].astype(int) < year)]
    return sub.groupby("feature")["mean_abs_shap"].mean()


def year_weights(rule: str, weighting: str, fdr_k: pd.DataFrame,
                 shap_k: pd.Series) -> pd.Series:
    """Signal weights of one configuration for one test year."""
    feats = sp.selected_features(rule, fdr_k)
    return sp.signal_weights(feats, weighting, fdr_k, shap_k)


# ---------------------------------------------------------------------------
# Signal assembly
# ---------------------------------------------------------------------------

def build_feature_cube(feat_df: pd.DataFrame, features: list[str],
                       start: str, end: str) -> dict[str, pd.DataFrame]:
    """Per-feature (date x ticker) frames, median-filled within each date.

    Equivalent to the per-day fill in ``generate_composite_signal``: a name that
    exists on a date but has a missing value gets that date's cross-sectional
    median; a name absent from the panel on a date stays NaN; a date on which the
    whole feature is missing stays NaN (and therefore nulls any composite that
    uses the feature, exactly as in the deployed code).
    """
    dates = feat_df.index.get_level_values("date")
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    sub = feat_df.loc[mask, features]
    exists = pd.Series(1.0, index=sub.index).unstack("ticker")
    cube = {}
    for f in features:
        wide = sub[f].unstack("ticker").astype(float)
        med = wide.median(axis=1)
        filled = wide.where(wide.notna(), pd.DataFrame(
            np.broadcast_to(med.to_numpy()[:, None], wide.shape),
            index=wide.index, columns=wide.columns))
        cube[f] = filled.where(exists.reindex_like(filled).notna())
    return cube


def composite_signal(cube: dict[str, pd.DataFrame], weights_by_year: dict[int, pd.Series],
                     dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Date x ticker composite: each date uses its calendar year's weights.

    Returns ``(signal, flat_dates)``. A year whose rule admits no feature (BHY on
    a short IC history often rejects nothing) has no signal; its dates come back
    as all-NaN rows and in ``flat_dates``, and the book holds cash for that year.
    A NaN row alone would make the simulator keep the previous year's positions.
    """
    columns = next(iter(cube.values())).columns
    pieces, flat = [], []
    for year, w in weights_by_year.items():
        yd = dates[dates.year == year]
        if len(yd) == 0:
            continue
        if w.empty:
            pieces.append(pd.DataFrame(np.nan, index=yd, columns=columns))
            flat.append(yd)
            continue
        acc = None
        for f, wf in w.items():
            term = wf * cube[f].loc[yd]
            acc = term if acc is None else acc + term
        pieces.append(acc)
    flat_dates = flat[0].append(flat[1:]) if flat else pd.DatetimeIndex([])
    return pd.concat(pieces).sort_index(), flat_dates.sort_values()


# ---------------------------------------------------------------------------
# Books for the three variants
# ---------------------------------------------------------------------------

def config_grid():
    for rule in sp.SELECTION_RULES:
        for weighting in sp.WEIGHTINGS:
            for rebal in sp.REBAL_FREQS:
                yield rule, weighting, rebal


def build_variant_books(name, weights_for, cube, feat_df, panel, sim_factory,
                        start, end) -> tuple[pd.DataFrame, list[dict]]:
    """Daily net P&L for all 54 configurations. ``weights_for(rule, weighting)``
    returns {year: weights} for the variant."""
    from src.backtest import books

    dates = next(iter(cube.values())).index
    cols, meta, sig_cache = [], [], {}
    sim = sim_factory()
    for rule, weighting, rebal in config_grid():
        key = (rule, weighting)
        if key not in sig_cache:
            sig_cache[key] = composite_signal(cube, weights_for(rule, weighting), dates)
        signal, flat_dates = sig_cache[key]
        book = books._run_book_pipeline(signal, feat_df, panel, sim,
                                        rebal, start, end, flat_dates=flat_dates)
        cols.append(book["net_pnl"].rename(f"{rule}|{weighting}|{rebal}"))
        meta.append({"rule": rule, "weighting": weighting, "rebal": rebal,
                     "is_deployed": (rule, weighting, rebal) == sp.DEPLOYED,
                     "n_flat_years": int(pd.DatetimeIndex(flat_dates).year.nunique())})
        log(f"    [{name}] {len(cols):2d}/54 {rule:<5s} {weighting:<5s} rebal={rebal:<2d}")
    return pd.concat(cols, axis=1), meta


def run_variant(name: str, matrix: pd.DataFrame, meta: list[dict],
                max_splits: int | None) -> tuple[pd.DataFrame, dict]:
    R = matrix.to_numpy(dtype=float)
    log(f"\n  CSCV [{name}]: {R.shape[1]} configs, S={N_BLOCKS}, "
        f"{comb(N_BLOCKS, N_BLOCKS // 2) if not max_splits else max_splits} splits")
    pbo, lam, is_sr, oos_sr = cscv_pbo(R, n_blocks=N_BLOCKS, max_splits=max_splits)
    slope = degradation_slope(is_sr, oos_sr)
    di = next(i for i, m in enumerate(meta) if m["is_deployed"])
    dsr = deflated_sharpe(R[:, di], n_trials=R.shape[1])
    flat = int((np.nanstd(R, axis=0) < 1e-12).sum())
    paths = pd.DataFrame({"variant": name, "lambda": lam,
                          "is_sharpe": is_sr, "oos_sharpe": oos_sr})
    summary = {"variant": name, "n_configs": int(R.shape[1]), "n_paths": int(len(lam)),
               "pbo": float(pbo), "lambda_mean": float(lam.mean()),
               "prob_lambda_positive": float((lam > 0).mean()),
               "degradation_slope": float(slope), "n_flat_configs": flat,
               "n_days": int(R.shape[0]), "deployed_dsr": dsr}
    log(f"    PBO={pbo:.4f}  slope={slope:+.4f}  DSR(deployed)={dsr['dsr']:.4f}  "
        f"SR_deployed={dsr['sr_ann']:.4f}  flat(zero-variance) configs={flat}")
    return paths, summary


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-splits", type=int, default=None)
    ap.add_argument("--no-manifest", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()

    from src.backtest import books
    from src.backtest.portfolio import PortfolioSimulator
    from src.features.feature_spec import feature_columns
    from src.data.lean_load import load_features_lean
    from src.fdr import daily_ic

    log("=== Walk-forward selection path (R1-7a) ===")
    import pyarrow.parquet as pq
    names = pq.read_schema(str(sp.FEAT_PATH)).names
    probe = pd.DataFrame(columns=names)
    features = feature_columns(probe)
    feat_df = pd.read_parquet(sp.FEAT_PATH, columns=features + ["s0_eligible"])
    ohlcv = pd.read_parquet(sp.OHLCV_PATH)
    fdr = pd.read_parquet(sp.FDR_PATH)
    shap_by_fold = pd.read_parquet(ROOT / "data" / "processed" / "shap_by_fold.parquet")
    # Rebuilt automatically when the panel is newer than the cached IC matrix.
    dic = daily_ic.load_or_compute(
        "track_a", lambda: load_features_lean(sp.FEAT_PATH), features, "target_track_a")

    tickers = feat_df.index.get_level_values("ticker").unique().tolist()
    panel = books.load_market_panel(ohlcv, tickers, sp.IS_START, sp.IS_END)
    cost = sp.COST_SETTINGS[0]
    sim_factory = lambda: PortfolioSimulator(config_path=str(sp.CFG_PATH),
                                             spread_bps=cost["spread_bps"],
                                             impact_coeff=cost["impact_coeff"])

    track_fdr = fdr.loc[fdr["track"] == TRACK].reset_index(drop=True)
    shap_full = (pd.read_parquet(ROOT / "data" / "processed" / "shap_summary.parquet")
                 .pipe(lambda d: d.loc[d["track"] == TRACK])
                 .groupby("feature")["mean_abs_shap"].mean())

    log("  Building the feature cube ...")
    cube = build_feature_cube(feat_df, features, sp.IS_START, sp.IS_END)

    years_full = list(range(2013, WF_LAST_YEAR + 1))
    years_wf = list(range(WF_FIRST_YEAR, WF_LAST_YEAR + 1))

    # --- per-year walk-forward selection (audit table) ---
    log("  Estimating walk-forward selections ...")
    fdr_k, shap_k, audit = {}, {}, []
    for y in years_wf:
        fdr_k[y] = selection_as_of(dic, y)
        shap_k[y] = shap_as_of(shap_by_fold, TRACK, y)
        for rule in sp.SELECTION_RULES:
            sel = sp.selected_features(rule, fdr_k[y])
            audit.append({"year": y, "rule": rule, "n_selected": len(sel),
                          "features": ",".join(sorted(sel)),
                          "n_ic_days_used": int(fdr_k[y]["n_days"].max())})
        log(f"    {y}: BH {int(fdr_k[y].bh_rejected.sum()):2d}  BHY {int(fdr_k[y].bhy_rejected.sum()):2d}"
            f"  ic days {int(fdr_k[y].n_days.max())}")
    pd.DataFrame(audit).to_parquet(OUT_SELECTION, index=False)

    def weights_full(years):
        return lambda rule, weighting: {
            y: sp.signal_weights(sp.selected_features(rule, track_fdr), weighting,
                                 track_fdr, shap_full) for y in years}

    def weights_wf(rule, weighting):
        return {y: year_weights(rule, weighting, fdr_k[y], shap_k[y]) for y in years_wf}

    variants = [
        ("fullis_2013_2021", weights_full(years_full), f"{years_full[0]}-01-01"),
        ("fullis_2014_2021", weights_full(years_wf), f"{WF_FIRST_YEAR}-01-01"),
        ("selection_path_54_wf", weights_wf, f"{WF_FIRST_YEAR}-01-01"),
    ]
    all_paths, summaries, returns = [], [], {}
    for name, wfun, start in variants:
        log(f"\n  Building variant {name} ({start} .. {sp.IS_END})")
        mat, meta = build_variant_books(name, wfun, cube, feat_df, panel,
                                        sim_factory, start, sp.IS_END)
        paths, summ = run_variant(name, mat, meta, args.max_splits)
        all_paths.append(paths)
        summaries.append(summ)
        for c in mat.columns:
            returns[f"{name}|{c}"] = mat[c]

    pd.concat(all_paths, ignore_index=True).to_parquet(OUT_PATHS, index=False)
    pd.DataFrame([{k: v for k, v in s.items() if k != "deployed_dsr"}
                  for s in summaries]).to_parquet(OUT_SUMMARY, index=False)
    pd.DataFrame(returns).to_parquet(OUT_RETURNS)

    payload = {"track": TRACK, "embargo_days": EMBARGO_DAYS,
               "wf_years": [WF_FIRST_YEAR, WF_LAST_YEAR], "variants": summaries,
               "elapsed_seconds": time.time() - t0,
               "note": ("fullis_2013_2021 reproduces the reported PBO (lower bound); "
                        "fullis_2014_2021 is the like-for-like comparator for the "
                        "walk-forward variant.")}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=float) + "\n")

    if not args.no_manifest and args.max_splits is None:
        for v in summaries:
            ns = f"pbo_selection_path.{TRACK}.{v['variant']}"
            meta = {"n_configs": v["n_configs"], "n_blocks": N_BLOCKS,
                    "n_days": v["n_days"], "embargo_days": EMBARGO_DAYS,
                    "source": "src/fdr/run_pbo_selection_path_wf.py"}
            manifest.record(f"{ns}.pbo", v["pbo"], stage="pbo", track="A", meta=meta)
            manifest.record(f"{ns}.degradation_slope", v["degradation_slope"],
                            stage="pbo", track="A")
            manifest.record(f"{ns}.n_configs", v["n_configs"], stage="pbo", track="A")
            manifest.record(f"{ns}.n_flat_configs", v["n_flat_configs"], stage="pbo", track="A")
            d = v["deployed_dsr"]
            manifest.record(f"{ns}.deployed_dsr", d["dsr"], stage="pbo", track="A",
                            meta={"sr_ann": d["sr_ann"], "T": d["T"], "n_trials": v["n_configs"]})
    log(f"\nTotal elapsed: {time.time() - t0:.0f}s")
    return payload


if __name__ == "__main__":
    main()
