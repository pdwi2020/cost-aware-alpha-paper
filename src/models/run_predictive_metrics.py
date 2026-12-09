"""Predictive metrics, model comparison tests and accuracy vs economics (Reviewer 3, Comment 3).

Reads the walk-forward out-of-sample predictions (wf_predictions_<track>.parquet,
written by run_walk_forward.py) and reports, per track, model and test fold:

- regression metrics for the return-forecasting models (Ridge, Lasso, RF,
  XGBoost, LightGBM): RMSE, MAE, out-of-sample R^2 against a zero forecast
  (the benchmark of Gu, Kelly and Xiu, 2020) and the cross-sectional R^2 (target
  and forecast demeaned per date, the part a market-neutral book can use);
- classification metrics on the sign of the target for every model (the
  logistic model's probability, every other model's score): accuracy, F1 and
  MCC at the natural threshold (0.5, or 0), and AUC;
- Diebold-Mariano tests of squared-error loss between every pair of regression
  models, and HAC tests of the daily IC difference between every pair of models;
- the economics: each model's predictions traded as a weekly long-short book
  through the same Screen 0, position rule and cost model as every other book,
  with net Sharpe per test year; and the rank correlation, across model x year,
  between predictive accuracy (daily IC, cross-sectional R^2) and net Sharpe.

    python3 -u src/models/run_predictive_metrics.py [--no-manifest]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.models.model_suite import daily_ic, daily_ic_series  # noqa: E402
from src.universe_paths import proc  # noqa: E402

TRACKS = ("track_a", "track_b")
REGRESSORS = ("ridge", "lasso", "rf", "xgb", "lgbm")
MODELS = REGRESSORS + ("logistic", "ensemble")
HAC_LAGS = 5                    # the 5-day target makes daily losses overlap
BOOK_REBAL = 5                  # weekly, the deployed frequency

OUT_FOLD = proc(ROOT, "predictive_metrics_by_fold.parquet")
OUT_POOLED = proc(ROOT, "predictive_metrics_pooled.parquet")
OUT_TESTS = proc(ROOT, "predictive_model_tests.parquet")
OUT_BOOKS = proc(ROOT, "predictive_model_books.parquet")
OUT_JSON = ROOT / "results" / "staging" / "predictive_metrics.json"


def log(msg: str) -> None:
    print(msg, flush=True)


def pred_path(tag: str) -> Path:
    return proc(ROOT, f"wf_predictions_{tag}.parquet")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def regression_metrics(y: np.ndarray, p: np.ndarray, dates: np.ndarray) -> dict:
    """RMSE, MAE, R^2 vs a zero forecast, and the cross-sectional R^2."""
    e = y - p
    yc = y - pd.Series(y).groupby(dates).transform("mean").to_numpy()
    pc = p - pd.Series(p).groupby(dates).transform("mean").to_numpy()
    return {
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "mae": float(np.mean(np.abs(e))),
        "r2_oos": float(1.0 - np.sum(e ** 2) / np.sum(y ** 2)),
        "r2_xs": float(1.0 - np.sum((yc - pc) ** 2) / np.sum(yc ** 2)),
    }


def classification_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """Sign classification of the target: accuracy, F1, MCC at ``threshold``, and AUC."""
    label = (y > 0).astype(int)
    hat = (score > threshold).astype(int)
    auc = roc_auc_score(label, score) if 0 < label.mean() < 1 else np.nan
    return {
        "accuracy": float((hat == label).mean()),
        "f1": float(f1_score(label, hat, zero_division=0)),
        "mcc": float(matthews_corrcoef(label, hat)),
        "auc": float(auc),
    }


def score_frame(df: pd.DataFrame, model: str, kind: str | None = None) -> dict:
    """All metrics of one prediction column on one block of predictions.

    ``kind``: "regression" (a return forecast: every metric), "probability"
    (classified at 0.5) or "score" (classified at 0); by default inferred from
    the model name.
    """
    if kind is None:
        kind = ("regression" if model in REGRESSORS
                else "probability" if model == "logistic" else "score")
    y = df["y"].to_numpy(dtype=float)
    p = df[model].to_numpy(dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    dates = df.index.get_level_values("date").to_numpy()[ok]
    out = {"daily_ic": daily_ic(p, y, dates), "n_obs": int(len(y))}
    out.update(classification_metrics(y, p, 0.5 if kind == "probability" else 0.0))
    if kind == "regression":
        out.update(regression_metrics(y, p, dates))
    return out


# ---------------------------------------------------------------------------
# Tests on daily series
# ---------------------------------------------------------------------------

def hac_mean_test(d: np.ndarray, lags: int = HAC_LAGS) -> tuple[float, float]:
    """Newey-West t and two-sided normal p for H0: E[d] = 0."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    T = len(d)
    u = d - d.mean()
    var = u @ u / T
    for k in range(1, lags + 1):
        var += 2.0 * (1.0 - k / (lags + 1)) * (u[k:] @ u[:-k]) / T
    t = d.mean() / np.sqrt(var / T) if var > 0 else np.nan
    return float(t), float(2.0 * norm.sf(abs(t))) if np.isfinite(t) else np.nan


def model_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise DM (squared error, regressors) and HAC tests of daily IC differences."""
    dates = df.index.get_level_values("date")
    sq = {m: ((df["y"] - df[m]) ** 2).groupby(dates).mean() for m in REGRESSORS}
    ics = {m: daily_ic_series(df[m], df["y"], dates) for m in MODELS}
    rows = []
    for a, b in combinations(REGRESSORS, 2):
        t, p = hac_mean_test((sq[a] - sq[b]).to_numpy())
        rows.append({"test": "dm_mse", "model_a": a, "model_b": b,
                     "mean_diff": float((sq[a] - sq[b]).mean()), "t": t, "p": p})
    for a, b in combinations(MODELS, 2):
        d = (ics[a] - ics[b]).dropna()
        t, p = hac_mean_test(d.to_numpy())
        rows.append({"test": "ic_diff", "model_a": a, "model_b": b,
                     "mean_diff": float(d.mean()), "t": t, "p": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Economics: every model's predictions as a weekly long-short book
# ---------------------------------------------------------------------------

def model_book_sharpes(pred: pd.DataFrame, models, feat_df, panel, sim,
                       start: str, end: str) -> pd.DataFrame:
    """Net and gross Sharpe per model and calendar year of a book on its predictions."""
    from src.backtest import books
    from src.features.xs_standardise import winsorise_zscore_wide

    rows = []
    for m in models:
        wide = pred[m].astype(float).unstack(level="ticker").sort_index()
        signal = winsorise_zscore_wide(wide)
        pnl = books._run_book_pipeline(signal, feat_df, panel, sim, BOOK_REBAL, start, end)
        for year, g in pnl.groupby(pnl.index.year):
            rows.append({"model": m, "year": int(year), **_sharpes(g)})
        rows.append({"model": m, "year": 0, **_sharpes(pnl)})          # 0 = whole span
    return pd.DataFrame(rows)


def _sharpes(g: pd.DataFrame) -> dict:
    out = {}
    for col, name in (("net_pnl", "net_sharpe"), ("gross_pnl", "gross_sharpe")):
        sd = g[col].std(ddof=1)
        out[name] = float(g[col].mean() / sd * np.sqrt(252)) if sd > 0 else 0.0
    out["annual_turnover"] = float(g["turnover"].mean() * 252)
    return out


def accuracy_vs_economics(by_fold: pd.DataFrame, books_df: pd.DataFrame) -> dict:
    """Spearman correlation across model x year of accuracy with net Sharpe."""
    yearly = books_df[books_df["year"] > 0].assign(fold=lambda d: d["year"].astype(str))
    merged = by_fold.merge(yearly, on=["track", "model", "fold"])
    out = {}
    for track, g in merged.groupby("track"):
        for metric in ("daily_ic", "r2_xs", "r2_oos", "auc"):
            sub = g[["net_sharpe", metric]].dropna()
            if len(sub) >= 5:
                rho, p = spearmanr(sub[metric], sub["net_sharpe"])
                out[f"{track}.{metric}"] = {"rho": float(rho), "p": float(p), "n": int(len(sub))}
    return out


# ---------------------------------------------------------------------------

def run() -> dict:
    from src.backtest import books
    from src.backtest.portfolio import PortfolioSimulator
    from src.fdr import run_pbo_selection_path as sp

    t0 = time.time()
    feat_df = pd.read_parquet(sp.FEAT_PATH, columns=["s0_eligible"])
    ohlcv = pd.read_parquet(sp.OHLCV_PATH)
    tickers = feat_df.index.get_level_values("ticker").unique().tolist()
    panel = books.load_market_panel(ohlcv, tickers, "2013-01-01", "2021-12-31")
    cost = sp.COST_SETTINGS[0]
    sim = PortfolioSimulator(config_path=str(sp.CFG_PATH), spread_bps=cost["spread_bps"],
                             impact_coeff=cost["impact_coeff"])

    fold_rows, pooled_rows, tests, book_rows = [], [], [], []
    for track in TRACKS:
        pred = pd.read_parquet(pred_path(track))
        pred = pred[np.isfinite(pred["y"])]
        log(f"  {track}: {len(pred):,} out-of-sample predictions, folds "
            f"{sorted(pred['fold'].unique())}")
        for m in MODELS:
            for fid, g in pred.groupby("fold"):
                fold_rows.append({"track": track, "model": m, "fold": str(fid), **score_frame(g, m)})
            pooled_rows.append({"track": track, "model": m, **score_frame(pred, m)})
        t = model_tests(pred)
        tests.append(t.assign(track=track))
        b = model_book_sharpes(pred, MODELS, feat_df, panel, sim, "2013-01-01", "2021-12-31")
        book_rows.append(b.assign(track=track))
        log(f"  {track}: metrics, tests and {len(MODELS)} model books  {time.time() - t0:.0f}s")

    by_fold = pd.DataFrame(fold_rows)
    pooled = pd.DataFrame(pooled_rows)
    tests_df = pd.concat(tests, ignore_index=True)
    books_df = pd.concat(book_rows, ignore_index=True)
    avse = accuracy_vs_economics(by_fold, books_df)

    by_fold.to_parquet(OUT_FOLD, index=False)
    pooled.to_parquet(OUT_POOLED, index=False)
    tests_df.to_parquet(OUT_TESTS, index=False)
    books_df.to_parquet(OUT_BOOKS, index=False)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"accuracy_vs_economics": avse, "hac_lags": HAC_LAGS,
                                    "book_rebal": BOOK_REBAL}, indent=2))
    log(f"  done in {time.time() - t0:.0f}s")
    return {"by_fold": by_fold, "pooled": pooled, "tests": tests_df, "books": books_df,
            "avse": avse}


def record(out: dict) -> None:
    from src import manifest

    def put(key, value, track, source):
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return
        manifest.record(key, float(value), stage="predictive_metrics",
                        track=track[-1].upper(), meta={"source": source})

    for r in out["pooled"].itertuples():
        for col in ("daily_ic", "rmse", "mae", "r2_oos", "r2_xs", "accuracy", "f1", "mcc", "auc"):
            if hasattr(r, col):
                put(f"predictive.{r.track}.{r.model}.{col}", getattr(r, col), r.track,
                    OUT_POOLED.name)
    whole = out["books"][out["books"]["year"] == 0]
    for r in whole.itertuples():
        put(f"predictive.{r.track}.{r.model}.book_net_sharpe", r.net_sharpe, r.track,
            OUT_BOOKS.name)
    for key, v in out["avse"].items():
        track, metric = key.split(".")
        put(f"predictive.{track}.rho_{metric}_vs_net_sharpe", v["rho"], track, OUT_JSON.name)
        put(f"predictive.{track}.rho_{metric}_vs_net_sharpe_p", v["p"], track, OUT_JSON.name)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-manifest", action="store_true")
    args = ap.parse_args(argv)
    log("=== Predictive metrics and accuracy vs economics (R3 C3) ===")
    out = run()
    if not args.no_manifest:
        record(out)
        log("  manifest: predictive.*")


if __name__ == "__main__":
    main()
