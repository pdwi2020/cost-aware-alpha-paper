"""Explicit-lag sensitivity (Reviewer 3, Comment 3).

The paper's models see history only through engineered features (returns,
volatilities and correlations over 5 to 252 days). This stage asks whether
feeding the models explicit lag stacks does better. Five raw daily series, each
known at the close of day t,

    ret        close-to-close return
    overnight  open / previous close - 1
    intraday   close / open - 1
    range      log(high / low)
    dvol       log dollar volume minus its mean over the previous 21 days

are winsorised and z-scored per date (the paper's rule), and a model at date t
sees the last L values of each: an input vector of 5L numbers for
L in {1, 5, 10, 20, 30}. Ridge and LightGBM are refitted on every walk-forward
fold (train from 2010, test 2013..2021, Screen 0 rows only) for both tracks,
alongside the same two models on the 30 engineered features under identical
settings ("eng"), so the comparison is like for like.

Settings (memory: the machine has 8 GB): at most 500,000 training rows per fold,
sampled with a fixed seed after standardisation; validation = the last 20% of
training dates; Ridge alpha chosen on validation daily IC; LightGBM early-stopped
on validation loss, then refitted on all sampled rows. Every (track, inputs,
fold) unit is checkpointed, so the run can be paused and resumed.

Outputs: wf_lag_predictions_<track>.parquet, and the metrics, model books and
accuracy-vs-economics correlations of run_predictive_metrics on them.

    python3 -u src/models/run_lag_study.py [--no-manifest]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.features.xs_standardise import winsorise_zscore_wide  # noqa: E402
from src.models.model_suite import daily_ic, make_fold_dates  # noqa: E402
from src.universe_paths import proc  # noqa: E402

LAGS = (1, 5, 10, 20, 30)
SERIES = ("ret", "overnight", "intraday", "range", "dvol")
INPUTS = ("eng",) + tuple(f"L{L}" for L in LAGS)
TRACKS = ("track_a", "track_b")
MAX_TRAIN_ROWS = 500_000
VAL_FRAC = 0.20
RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0)
LGBM_PARAMS = dict(num_leaves=31, learning_rate=0.05, n_estimators=400,
                   min_child_samples=200, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=4)
EARLY_STOP = 30
SEED = 42
RET_CAP = 0.50                  # the panel's sanitising cap
DVOL_WINDOW = 21

OUT_FOLD = proc(ROOT, "lag_study_by_fold.parquet")
OUT_POOLED = proc(ROOT, "lag_study_pooled.parquet")
OUT_TESTS = proc(ROOT, "lag_study_tests.parquet")
OUT_BOOKS = proc(ROOT, "lag_study_books.parquet")
OUT_JSON = ROOT / "results" / "staging" / "lag_study.json"


def log(msg: str) -> None:
    print(msg, flush=True)


def pred_path(track: str) -> Path:
    return proc(ROOT, f"wf_lag_predictions_{track}.parquet")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def base_series(ohlcv: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The five raw series as (date x ticker) frames, values known at the close of t."""
    wide = {c: ohlcv.pivot(index="date", columns="ticker", values=c).sort_index().astype(float)
            for c in ("open", "high", "low", "close", "volume")}
    close, open_ = wide["close"], wide["open"]
    pos = lambda x: x.where(x > 0)                                  # noqa: E731
    logdv = np.log(pos(close * wide["volume"]))
    return {
        "ret": (close / close.shift(1) - 1.0).clip(-RET_CAP, RET_CAP),
        "overnight": (pos(open_) / close.shift(1) - 1.0).clip(-RET_CAP, RET_CAP),
        "intraday": (close / pos(open_) - 1.0).clip(-RET_CAP, RET_CAP),
        "range": np.log(pos(wide["high"]) / pos(wide["low"])).clip(0.0, 1.0),
        "dvol": logdv - logdv.shift(1).rolling(DVOL_WINDOW, min_periods=DVOL_WINDOW).mean(),
    }


def standardised_arrays(series: dict[str, pd.DataFrame]) -> tuple[np.ndarray, pd.Index, pd.Index]:
    """(series, date, ticker) float32 cube, each series winsorised and z-scored per date, NaN -> 0."""
    dates = series["ret"].index
    tickers = series["ret"].columns
    cube = np.zeros((len(SERIES), len(dates), len(tickers)), dtype=np.float32)
    for i, name in enumerate(SERIES):
        z = winsorise_zscore_wide(series[name].reindex(index=dates, columns=tickers))
        cube[i] = np.nan_to_num(z.to_numpy(dtype=np.float32), nan=0.0)
    return cube, dates, tickers


def lag_matrix(cube: np.ndarray, d_idx: np.ndarray, t_idx: np.ndarray, L: int) -> np.ndarray:
    """Rows x (5 L) inputs: column s*L + l is series s at date index d - l (0 before the data)."""
    X = np.zeros((len(d_idx), len(SERIES) * L), dtype=np.float32)
    for s in range(len(SERIES)):
        for lag in range(L):
            d = d_idx - lag
            ok = d >= 0
            X[ok, s * L + lag] = cube[s, d[ok], t_idx[ok]]
    return X


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def _split(dates: np.ndarray) -> np.ndarray:
    """True for validation rows: the last VAL_FRAC of the training dates."""
    u = np.sort(np.unique(dates))
    return dates >= u[-max(1, int(len(u) * VAL_FRAC))]


def fit_predict(X_tr, y_tr, d_tr, X_te) -> dict[str, np.ndarray]:
    """Ridge (alpha on validation daily IC) and LightGBM (early-stopped), refitted on all rows."""
    import lightgbm as lgb
    from sklearn.linear_model import Ridge

    val = _split(d_tr)
    best = max(RIDGE_ALPHAS, key=lambda a: np.nan_to_num(daily_ic(
        Ridge(alpha=a).fit(X_tr[~val], y_tr[~val]).predict(X_tr[val]), y_tr[val], d_tr[val]),
        nan=-np.inf))
    ridge = Ridge(alpha=best).fit(X_tr, y_tr)

    probe = lgb.LGBMRegressor(random_state=SEED, **LGBM_PARAMS)
    probe.fit(X_tr[~val], y_tr[~val], eval_set=[(X_tr[val], y_tr[val])],
              callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    n_iter = max(10, int(probe.best_iteration_ or LGBM_PARAMS["n_estimators"]))
    params = {**LGBM_PARAMS, "n_estimators": n_iter}
    gbm = lgb.LGBMRegressor(random_state=SEED, **params).fit(X_tr, y_tr)
    return {"ridge": ridge.predict(X_te).astype(np.float32),
            "lgbm": gbm.predict(X_te).astype(np.float32)}


def unit(track, inputs, fd, rows, y, cube, d_pos, t_pos, eng):
    """One (track, inputs, fold): predictions on the fold's test rows."""
    dates = rows.get_level_values("date")
    tr = np.asarray((dates >= pd.Timestamp(fd["train_start"])) & (dates <= pd.Timestamp(fd["train_end"])))
    te = np.asarray((dates >= pd.Timestamp(fd["test_start"])) & (dates <= pd.Timestamp(fd["test_end"])))
    tr_idx = np.flatnonzero(tr)
    if len(tr_idx) > MAX_TRAIN_ROWS:
        tr_idx = np.sort(np.random.default_rng(SEED + int(fd["fold_id"])).choice(
            tr_idx, MAX_TRAIN_ROWS, replace=False))
    te_idx = np.flatnonzero(te)

    if inputs == "eng":
        X_tr, X_te = eng[tr_idx], eng[te_idx]
    else:
        L = int(inputs[1:])
        X_tr = lag_matrix(cube, d_pos[tr_idx], t_pos[tr_idx], L)
        X_te = lag_matrix(cube, d_pos[te_idx], t_pos[te_idx], L)
    preds = fit_predict(X_tr, y[tr_idx], dates[tr_idx].to_numpy(), X_te)
    out = pd.DataFrame({"y": y[te_idx]}, index=rows[te_idx])
    for m, p in preds.items():
        out[f"{m}_{inputs}"] = p
    return out


def engineered_inputs(feat_df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """The 30 engineered features, winsorised and z-scored per date, NaN -> 0 (float32)."""
    from src.models.model_suite import _xs_winsorize_zscore

    X = _xs_winsorize_zscore(feat_df[features].to_numpy(dtype=np.float64),
                             feat_df.index.get_level_values("date").to_numpy())
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ---------------------------------------------------------------------------

def run() -> dict:
    from src.checkpoint import CHECKPOINT_ROOT, Checkpoints, stamp_of
    from src.fdr import run_pbo_selection_path as sp
    from src.features.feature_spec import feature_columns
    from src.models import run_predictive_metrics as pm
    import pyarrow.parquet as pq

    t0 = time.time()
    names = pq.read_schema(str(sp.FEAT_PATH)).names
    features = feature_columns(pd.DataFrame(columns=names))
    ckpt = Checkpoints(CHECKPOINT_ROOT / "lag_study",
                       stamp_of(sp.FEAT_PATH, sp.OHLCV_PATH, Path(__file__)))
    folds = make_fold_dates(train_start="2010-01-01", warmup_end_year=2012, test_end_year=2021)

    ohlcv = pd.read_parquet(sp.OHLCV_PATH, columns=["ticker", "date", "open", "high", "low",
                                                     "close", "volume"])
    ohlcv = ohlcv[(ohlcv["date"] >= "2009-06-01") & (ohlcv["date"] <= "2021-12-31")]
    cube, cube_dates, cube_tickers = standardised_arrays(base_series(ohlcv))
    del ohlcv
    log(f"  inputs cube {cube.shape}  {time.time() - t0:.0f}s")

    frames = {}
    for track in TRACKS:
        feat_df = pd.read_parquet(sp.FEAT_PATH, columns=features + ["s0_eligible", f"target_{track}"])
        d = feat_df.index.get_level_values("date")
        keep = (feat_df["s0_eligible"].astype(bool) & feat_df[f"target_{track}"].notna()
                & (d >= pd.Timestamp("2010-01-01")) & (d <= pd.Timestamp("2021-12-31")))
        feat_df = feat_df[np.asarray(keep)]
        rows = feat_df.index
        y = feat_df[f"target_{track}"].to_numpy(dtype=np.float32)
        d_pos = cube_dates.get_indexer(rows.get_level_values("date"))
        t_pos = cube_tickers.get_indexer(rows.get_level_values("ticker"))
        ok = (d_pos >= 0) & (t_pos >= 0)
        rows, y, d_pos, t_pos = rows[ok], y[ok], d_pos[ok], t_pos[ok]
        eng = engineered_inputs(feat_df[ok], features)
        del feat_df
        log(f"  {track}: {len(rows):,} rows")

        parts = []
        for inputs in INPUTS:
            per_fold = []
            for fd in folds:
                key = f"{track}_{inputs}_{fd['fold_id']}"
                got = ckpt.load_frame(key)
                if got is None:
                    tu = time.time()
                    got = unit(track, inputs, fd, rows, y, cube, d_pos, t_pos, eng)
                    ckpt.save_frame(key, got)
                    ics = {c: daily_ic(got[c], got["y"], got.index.get_level_values("date"))
                           for c in got.columns if c != "y"}
                    log(f"    {key:<22s} " + "  ".join(f"{c} {v:+.4f}" for c, v in ics.items())
                        + f"  {time.time() - tu:.0f}s")
                per_fold.append(got.assign(fold=fd["fold_id"]))
            parts.append(pd.concat(per_fold))
        merged = parts[0]
        for p in parts[1:]:
            merged = merged.join(p.drop(columns=["y", "fold"]), how="inner")
        merged.to_parquet(pred_path(track))
        frames[track] = merged
        del eng

    # Metrics, tests and books, with the machinery of the main predictive-metrics stage
    from src.backtest import books
    from src.backtest.portfolio import PortfolioSimulator

    feat_s0 = pd.read_parquet(sp.FEAT_PATH, columns=["s0_eligible"])
    ohlcv = pd.read_parquet(sp.OHLCV_PATH)
    panel = books.load_market_panel(ohlcv, feat_s0.index.get_level_values("ticker").unique().tolist(),
                                    "2013-01-01", "2021-12-31")
    cost = sp.COST_SETTINGS[0]
    sim = PortfolioSimulator(config_path=str(sp.CFG_PATH), spread_bps=cost["spread_bps"],
                             impact_coeff=cost["impact_coeff"])
    cols = [f"{m}_{i}" for i in INPUTS for m in ("ridge", "lgbm")]
    fold_rows, pooled_rows, tests, book_rows = [], [], [], []
    for track, pred in frames.items():
        for c in cols:
            for fid, g in pred.groupby("fold"):
                fold_rows.append({"track": track, "model": c, "fold": str(fid),
                                  **pm.score_frame(g, c, "regression")})
            pooled_rows.append({"track": track, "model": c, **pm.score_frame(pred, c, "regression")})
        dates = pred.index.get_level_values("date")
        for m in ("ridge", "lgbm"):
            base = pm.daily_ic_series(pred[f"{m}_eng"], pred["y"], dates)
            for i in INPUTS[1:]:
                diff = (pm.daily_ic_series(pred[f"{m}_{i}"], pred["y"], dates) - base).dropna()
                t, p = pm.hac_mean_test(diff.to_numpy())
                tests.append({"track": track, "model": m, "inputs": i, "vs": "eng",
                              "ic_diff": float(diff.mean()), "t": t, "p": p})
        b = pm.model_book_sharpes(pred, cols, feat_s0, panel, sim, "2013-01-01", "2021-12-31")
        book_rows.append(b.assign(track=track))
        log(f"  {track}: metrics and {len(cols)} books  {time.time() - t0:.0f}s")

    by_fold = pd.DataFrame(fold_rows)
    books_df = pd.concat(book_rows, ignore_index=True)
    avse = pm.accuracy_vs_economics(by_fold, books_df)
    # Pooled with the main model suite, when its stage has run
    if pm.OUT_FOLD.exists() and pm.OUT_BOOKS.exists():
        avse_all = pm.accuracy_vs_economics(
            pd.concat([by_fold, pd.read_parquet(pm.OUT_FOLD)], ignore_index=True),
            pd.concat([books_df, pd.read_parquet(pm.OUT_BOOKS)], ignore_index=True))
    else:
        avse_all = {}

    by_fold.to_parquet(OUT_FOLD, index=False)
    pd.DataFrame(pooled_rows).to_parquet(OUT_POOLED, index=False)
    pd.DataFrame(tests).to_parquet(OUT_TESTS, index=False)
    books_df.to_parquet(OUT_BOOKS, index=False)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"accuracy_vs_economics_lag": avse,
                                    "accuracy_vs_economics_all_models": avse_all,
                                    "max_train_rows": MAX_TRAIN_ROWS, "lags": list(LAGS),
                                    "series": list(SERIES)}, indent=2))
    log(f"  done in {time.time() - t0:.0f}s")
    return {"pooled": pd.DataFrame(pooled_rows), "tests": pd.DataFrame(tests),
            "books": books_df, "avse": avse, "avse_all": avse_all}


def record(out: dict) -> None:
    from src import manifest

    def put(key, value, track, source):
        if value is not None and np.isfinite(value):
            manifest.record(key, float(value), stage="lag_study", track=track[-1].upper(),
                            meta={"source": source})

    for r in out["pooled"].itertuples():
        for col in ("daily_ic", "r2_xs", "r2_oos", "rmse", "mae", "auc"):
            put(f"lagstudy.{r.track}.{r.model}.{col}", getattr(r, col), r.track, OUT_POOLED.name)
    for r in out["books"][out["books"]["year"] == 0].itertuples():
        put(f"lagstudy.{r.track}.{r.model}.book_net_sharpe", r.net_sharpe, r.track, OUT_BOOKS.name)
    for r in out["tests"].itertuples():
        put(f"lagstudy.{r.track}.{r.model}_{r.inputs}.ic_diff_vs_eng_p", r.p, r.track, OUT_TESTS.name)
    for name, block in (("lag", out["avse"]), ("all", out["avse_all"])):
        for key, v in block.items():
            track, metric = key.split(".")
            put(f"lagstudy.{track}.rho_{metric}_vs_net_sharpe_{name}", v["rho"], track, OUT_JSON.name)
            put(f"lagstudy.{track}.rho_{metric}_vs_net_sharpe_{name}_p", v["p"], track, OUT_JSON.name)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-manifest", action="store_true")
    args = ap.parse_args(argv)
    log("=== Explicit-lag sensitivity (R3 C3) ===")
    out = run()
    if not args.no_manifest:
        record(out)
        log("  manifest: lagstudy.*")


if __name__ == "__main__":
    main()
