"""Walk-forward model suite: Logistic, Ridge, Lasso, RF, XGBoost, LightGBM.

Preprocessing follows Gu, Kelly & Xiu (2020, RFS):
  - Cross-sectional winsorize at 1/99% per date (xs features)
  - Cross-sectional z-score per date (xs features)
  - Time-series z-score using training stats (macro features)
  - NaN filled with 0 after normalization

IC = Spearman rank correlation between predicted signal and actual returns.
"""

import sys
import time
import warnings
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")   # suppress all — warnings go to log and obscure progress

from src.features.feature_spec import feature_columns as _feature_columns
from src.features.xs_standardise import WINSOR_Q, winsorise_zscore_rows


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def _xs_winsorize_zscore(X: np.ndarray, dates: np.ndarray, q: float = WINSOR_Q) -> np.ndarray:
    """Cross-sectional winsorize + z-score per unique date (src.features.xs_standardise).

    X: (N, D) float array.  dates: (N,) array of date labels.
    """
    result = X.copy().astype(np.float64)
    for d in np.unique(dates):
        mask = dates == d
        result[mask] = winsorise_zscore_rows(result[mask], q)
    return result


def _ts_zscore(X_train: np.ndarray, X_test: np.ndarray) -> tuple:
    """Time-series z-score: fit mean/std on train, apply to both."""
    mu  = np.nanmean(X_train, axis=0)
    sig = np.nanstd(X_train,  axis=0)
    sig[sig < 1e-8] = 1.0
    return (X_train - mu) / sig, (X_test - mu) / sig


def preprocess(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    q: float = 0.01,
) -> tuple:
    """Preprocess features for one fold.

    Columns come from ``feature_spec.feature_columns`` (the 30 features of the
    frozen specification), not from whatever the caller happens to pass, so
    extra columns in the frame -- ``s0_eligible``, ``adv_usd``, regime labels,
    the dropped broadcast macros -- are never model inputs. All 30 are
    cross-sectional (stock-level signals that survive daily demeaning); macro
    information re-enters only through the stock-specific beta interactions
    (beta_x_vix, beta_x_term_spread, credit_beta_x_credit), which do vary
    across names and so receive the same cross-sectional treatment.

    Returns (X_tr_np, X_te_np, feat_cols): float32 arrays, NaN → 0.
    """
    # Derive the canonical feature set from the training frame columns.
    all_cols = _feature_columns(X_train)

    X_tr = X_train[all_cols].values.astype(np.float64)
    X_te = X_test[all_cols].values.astype(np.float64)

    dates_tr = X_train.index.get_level_values("date").values
    dates_te = X_test.index.get_level_values("date").values

    # All retained features are cross-sectional: winsorize + z-score per date.
    X_tr = _xs_winsorize_zscore(X_tr, dates_tr, q)
    X_te = _xs_winsorize_zscore(X_te, dates_te, q)

    np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0, copy=False)

    return X_tr.astype(np.float32), X_te.astype(np.float32), all_cols


def ic(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Spearman IC, ignoring NaN in y_true."""
    valid = ~np.isnan(y_true)
    if valid.sum() < 10:
        return np.nan
    pred_v = y_pred[valid]
    true_v = y_true[valid]
    if not np.all(np.isfinite(pred_v)) or np.std(pred_v) < 1e-8:
        return np.nan
    val = float(spearmanr(pred_v, true_v)[0])
    return val if np.isfinite(val) else np.nan


def daily_ic_series(y_pred, y_true, dates, min_names: int = 10) -> pd.Series:
    """Cross-sectional Spearman correlation of prediction and target on each date.

    Dates with fewer than ``min_names`` finite pairs, or constant ranks, are dropped.
    """
    df = pd.DataFrame({"d": np.asarray(dates), "p": np.asarray(y_pred, dtype=float),
                       "y": np.asarray(y_true, dtype=float)})
    df = df[np.isfinite(df["p"]) & np.isfinite(df["y"])]
    df = df[df.groupby("d")["p"].transform("size") >= min_names]
    if df.empty:
        return pd.Series(dtype=float)
    by = df["d"]
    rp = df.groupby("d")["p"].rank()
    ry = df.groupby("d")["y"].rank()
    rp = rp - rp.groupby(by).transform("mean")
    ry = ry - ry.groupby(by).transform("mean")
    num = (rp * ry).groupby(by).sum()
    den = np.sqrt((rp ** 2).groupby(by).sum() * (ry ** 2).groupby(by).sum())
    return (num / den.where(den > 0)).dropna()


def daily_ic(y_pred, y_true, dates, min_names: int = 10) -> float:
    """The manuscript's IC: the mean over dates of the cross-sectional Spearman correlation.

    ``ic`` above pools every row of a fold into one correlation, which mixes
    time-series variation into a cross-sectional estimand; it is kept only as
    the hyperparameter-selection score, so the fitted models are unchanged.
    """
    ics = daily_ic_series(y_pred, y_true, dates, min_names)
    return float(ics.mean()) if len(ics) else np.nan


def per_date_zscore(pred: pd.Series, dates) -> pd.Series:
    """Cross-sectional z-score of one model's predictions on each date (0 where constant)."""
    g = pred.groupby(np.asarray(dates))
    sd = g.transform("std", ddof=0)
    return ((pred - g.transform("mean")) / sd.where(sd > 0)).fillna(0.0)


ENSEMBLE_SHRINKAGE = 0.5      # src.models.ensemble: half IC-weighted, half equal
ENSEMBLE_MIN_HISTORY = 2      # equal weights until two folds of history exist
EMBARGO_DAYS = 5              # the target runs to t+5: a fold's last 5 ICs are not
                              # observable when the next fold starts


def ensemble_weights(prior_ics: list[dict], models: list[str]) -> dict:
    """Ensemble weights for a fold from earlier folds' out-of-sample ICs only.

    The rule of ``src.models.ensemble.expanding_weights``: equal weights until
    ``ENSEMBLE_MIN_HISTORY`` folds exist, then positive mean past IC shrunk
    halfway to equal weights.
    """
    from src.models.ensemble import _ic_to_weights

    if len(prior_ics) < ENSEMBLE_MIN_HISTORY:
        return {m: 1.0 / len(models) for m in models}
    past = pd.DataFrame(prior_ics)[models].mean()
    return _ic_to_weights(past, shrinkage=ENSEMBLE_SHRINKAGE).to_dict()


# ---------------------------------------------------------------------------
# Model suite
# ---------------------------------------------------------------------------

class ModelSuite:
    """Fits all 6 models on each walk-forward fold; returns IC per model per fold."""

    MODEL_NAMES = ["logistic", "ridge", "lasso", "rf", "xgb", "lgbm"]

    def __init__(self, config_path: str = "configs/models.yaml", seed: int = 42):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
        self.seed = seed
        self._fitted: dict = {}            # {fold_id: {model_name: fitted_model}}
        self._feature_cols: list = []      # set during first fit_fold call
        self._fold_ics: dict = {}          # {fold_id: {model_name: IC}}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_fold(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        fold_id: str,
    ) -> dict:
        """Fit all 6 models on one fold. Returns {model_name: daily IC}.

        The fold's out-of-sample predictions (and the target) are left in
        ``self._last_preds``, indexed like the test rows.
        """
        # Align: drop rows where target is NaN
        tr_mask = y_train.notna()
        te_mask = y_test.notna()
        X_tr_raw = X_train[tr_mask]
        y_tr     = y_train[tr_mask].values.astype(np.float32)
        X_te_raw = X_test[te_mask]
        y_te     = y_test[te_mask].values.astype(np.float32)

        # Preprocess
        X_tr, X_te, feat_cols = preprocess(X_tr_raw, X_te_raw)
        if not self._feature_cols:
            self._feature_cols = feat_cols

        # Validation split: last val_frac of training dates (chronological)
        val_frac = 0.20
        dates_tr = X_tr_raw.index.get_level_values("date")
        unique_tr_dates = np.sort(dates_tr.unique())
        n_val_dates = max(1, int(len(unique_tr_dates) * val_frac))
        val_cutoff  = unique_tr_dates[-n_val_dates]
        is_val = dates_tr >= val_cutoff
        X_tv_full, y_tv_full = X_tr[~is_val], y_tr[~is_val]   # train-minus-val
        X_vl,      y_vl      = X_tr[is_val],  y_tr[is_val]    # val

        # Cap grid-search training data at MAX_GRID_ROWS for speed on large folds.
        # Final model is always fit on the full data.
        MAX_GRID_ROWS = 300_000
        if len(X_tv_full) > MAX_GRID_ROWS:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(X_tv_full), MAX_GRID_ROWS, replace=False)
            X_tv, y_tv = X_tv_full[idx], y_tv_full[idx]
        else:
            X_tv, y_tv = X_tv_full, y_tv_full

        # Binary target for logistic
        y_tv_bin = (y_tv > 0).astype(int)

        # X_full = full train data for final model fits (may be larger than X_tv)
        X_full = np.vstack([X_tv_full, X_vl])
        y_full = np.concatenate([y_tv_full, y_vl])
        y_full_bin = (y_full > 0).astype(int)

        models = {
            "ridge":    self._best_ridge(X_tv, y_tv, X_vl, y_vl, X_full, y_full),
            "lasso":    self._best_lasso(X_tv, y_tv, X_vl, y_vl, X_full, y_full),
            "logistic": self._best_logistic(X_tv, y_tv_bin, X_vl, y_vl, X_full, y_full_bin),
            "rf":       self._best_rf(X_tv, y_tv, X_vl, y_vl, X_full, y_full),
            "xgb":      self._best_xgb(X_tv, y_tv, X_vl, y_vl, X_full, y_full),
            "lgbm":     self._best_lgbm(X_tv, y_tv, X_vl, y_vl, X_full, y_full),
        }

        # Predict on test; score with the daily cross-sectional IC
        dates_te = X_te_raw.index.get_level_values("date")
        fold_ic = {}
        preds = pd.DataFrame({"y": y_te}, index=X_te_raw.index)
        for name, model in models.items():
            if name == "logistic":
                pred = model.predict_proba(X_te)[:, 1]
            else:
                pred = model.predict(X_te)
            fold_ic[name] = daily_ic(pred, y_te, dates_te)
            preds[name] = pred.astype(np.float32)

        self._fitted[fold_id] = models
        self._last_preds = preds
        return fold_ic

    def fit_all_folds(
        self,
        features: pd.DataFrame,
        targets: pd.Series,
        fold_dates: list,
        checkpoints=None,
        unit_prefix: str = "",
    ) -> pd.DataFrame:
        """Walk-forward loop. Returns DataFrame: index=fold_id, columns=model names.

        With ``checkpoints`` (a ``src.checkpoint.Checkpoints``) each completed
        fold's ICs and test predictions are saved under ``<unit_prefix><fold_id>``
        (and ``..._pred``) and a fold whose checkpoints are current is not refitted.

        Each fold's ensemble IC uses weights from earlier folds' out-of-sample
        ICs only (``ensemble_weights``); the out-of-sample predictions of every
        fold are left in ``self.predictions_`` and the weights in
        ``self.ensemble_weights_``. Folds are independent: the one
        random draw (grid subsample) is seeded from ``self.seed`` inside the
        fold, so a resumed run returns the same numbers as an uninterrupted one.
        Skipped folds do not populate ``self._fitted``.

        If `features` contains an `s0_eligible` column, only rows where
        s0_eligible is truthy are included in training and test sets, matching
        the cross-sectional estimand (Screen 0 eligible universe only).
        """
        records, pred_frames, weight_rows, prior = [], [], [], []
        for fd in fold_dates:
            fid = fd["fold_id"]
            key = f"{unit_prefix}{fid}"
            cached = checkpoints.load_json(key) if checkpoints else None
            cached_pred = checkpoints.load_frame(f"{key}_pred") if checkpoints else None
            if cached is not None and cached_pred is not None:
                print(f"\n  Fold {fid}: checkpoint reused", flush=True)
                fold_ic, preds = cached, cached_pred
            else:
                print(f"\n  Fold {fid}  train={fd['train_start']}→{fd['train_end']}  "
                      f"test={fd['test_start']}→{fd['test_end']}", flush=True)

                dates = features.index.get_level_values("date")
                tr_mask = (dates >= pd.Timestamp(fd["train_start"])) & \
                          (dates <= pd.Timestamp(fd["train_end"]))
                te_mask = (dates >= pd.Timestamp(fd["test_start"])) & \
                          (dates <= pd.Timestamp(fd["test_end"]))

                # Restrict to s0_eligible rows if the column is present.
                if "s0_eligible" in features.columns:
                    elig = features["s0_eligible"].astype(bool)
                    tr_mask = tr_mask & elig
                    te_mask = te_mask & elig

                t_fold = time.time()
                print(f"    train: {tr_mask.sum():,} rows  test: {te_mask.sum():,} rows", flush=True)
                fold_ic = self.fit_fold(features[tr_mask], targets[tr_mask],
                                        features[te_mask], targets[te_mask], fid)
                preds = self._last_preds
                for name, val in fold_ic.items():
                    print(f"    IC {name:<12s} = {val:+.4f}", flush=True)
                print(f"    fold time: {time.time() - t_fold:.0f}s", flush=True)
                if checkpoints:
                    checkpoints.save_frame(f"{key}_pred", preds)
                    checkpoints.save_json(key, fold_ic)

            # Ensemble: per-date z-scored predictions (the logistic model outputs
            # probabilities, the others returns), weighted by EARLIER folds' ICs.
            models = list(fold_ic)
            w = ensemble_weights(prior, models)
            pdates = preds.index.get_level_values("date")
            ens = sum(w[m] * per_date_zscore(preds[m].astype(float), pdates) for m in models)
            rec = {**fold_ic, "ensemble": daily_ic(ens, preds["y"], pdates)}
            print(f"    IC {'ensemble':<12s} = {rec['ensemble']:+.4f}  (weights from "
                  f"{len(prior)} earlier fold(s))", flush=True)
            # The weights for the next fold may use this fold's IC only up to the
            # last date whose 5-day target is complete when the next fold starts.
            keep = pdates < np.sort(pdates.unique())[-EMBARGO_DAYS]
            prior.append({m: daily_ic(preds.loc[keep, m], preds.loc[keep, "y"], pdates[keep])
                          for m in models})
            self._fold_ics[fid] = rec
            records.append({"fold": fid, **rec})
            weight_rows.append({"fold": fid, **w})
            pred_frames.append(preds.assign(ensemble=ens.astype(np.float32), fold=fid))

        self.predictions_ = pd.concat(pred_frames) if pred_frames else None
        self.ensemble_weights_ = pd.DataFrame(weight_rows).set_index("fold") if weight_rows else None
        return pd.DataFrame(records).set_index("fold")

    # ------------------------------------------------------------------
    # Private fitters
    # ------------------------------------------------------------------

    def _best_ridge(self, X_tv, y_tv, X_vl, y_vl, X_full, y_full):
        best_ic, best_a = -np.inf, 1.0
        for a in self.cfg["ridge"]["alpha_values"]:
            m = Ridge(alpha=a).fit(X_tv, y_tv)
            s = ic(m.predict(X_vl), y_vl)
            if not np.isnan(s) and s > best_ic:
                best_ic, best_a = s, a
        return Ridge(alpha=best_a).fit(X_full, y_full)

    def _best_lasso(self, X_tv, y_tv, X_vl, y_vl, X_full, y_full):
        best_ic, best_a = -np.inf, self.cfg["lasso"]["alpha_values"][0]
        for a in self.cfg["lasso"]["alpha_values"]:
            m = Lasso(alpha=a, max_iter=5000).fit(X_tv, y_tv)
            s = ic(m.predict(X_vl), y_vl)
            if not np.isnan(s) and s > best_ic:
                best_ic, best_a = s, a
        final = Lasso(alpha=best_a, max_iter=5000).fit(X_full, y_full)
        # Guard: alpha selected on subsampled grid can over-regularize on larger X_full.
        # If all coefs zero, walk back through alphas in ascending order until non-trivial.
        if np.all(final.coef_ == 0) or np.std(final.predict(X_full)) < 1e-8:
            for a in sorted(self.cfg["lasso"]["alpha_values"]):
                final = Lasso(alpha=a, max_iter=5000).fit(X_full, y_full)
                if np.any(final.coef_ != 0) and np.std(final.predict(X_full)) > 1e-8:
                    break
        return final

    def _best_logistic(self, X_tv, y_tv_bin, X_vl, y_vl, X_full, y_full_bin):
        best_ic, best_c = -np.inf, 0.1
        for c in self.cfg["logistic"]["C_values"]:
            m = LogisticRegression(
                C=c, penalty="l2", max_iter=self.cfg["logistic"]["max_iter"],
                solver="saga", n_jobs=-1,      # saga scales better to large N
                random_state=self.seed,        # saga shuffles; unseeded it was irreproducible
            ).fit(X_tv, y_tv_bin)
            s = ic(m.predict_proba(X_vl)[:, 1], y_vl)
            if not np.isnan(s) and s > best_ic:
                best_ic, best_c = s, c
        return LogisticRegression(
            C=best_c, penalty="l2", max_iter=self.cfg["logistic"]["max_iter"],
            solver="saga", n_jobs=-1, random_state=self.seed,
        ).fit(X_full, y_full_bin)

    def _best_rf(self, X_tv, y_tv, X_vl, y_vl, X_full, y_full):
        cfg = self.cfg["random_forest"]
        best_ic, best_params = -np.inf, (5, 100)
        for depth in cfg["max_depth_values"]:
            for leaf in cfg["min_samples_leaf_values"]:
                m = RandomForestRegressor(
                    n_estimators=50,          # fast grid search
                    max_depth=depth,
                    max_features="sqrt",      # sqrt(38)≈6 vs default 38 → ~5× faster
                    min_samples_leaf=leaf, n_jobs=-1,
                    random_state=self.seed,
                ).fit(X_tv, y_tv)
                s = ic(m.predict(X_vl), y_vl)
                if not np.isnan(s) and s > best_ic:
                    best_ic, best_params = s, (depth, leaf)
        depth, leaf = best_params
        return RandomForestRegressor(
            n_estimators=200, max_depth=depth,
            max_features="sqrt",
            min_samples_leaf=leaf, n_jobs=-1,
            random_state=self.seed,
        ).fit(X_full, y_full)

    def _best_xgb(self, X_tv, y_tv, X_vl, y_vl, X_full, y_full):
        cfg = self.cfg["xgboost"]
        best_ic, best_params, best_iters = -np.inf, (3, 0.05), 200
        for depth in cfg["max_depth_values"]:
            for eta in cfg["eta_values"]:
                m = xgb.XGBRegressor(
                    max_depth=depth, learning_rate=eta,
                    n_estimators=cfg["n_estimators"],
                    subsample=cfg["subsample"],
                    colsample_bytree=cfg["colsample_bytree"],
                    early_stopping_rounds=cfg["early_stopping_rounds"],
                    eval_metric="rmse", verbosity=0,
                    random_state=self.seed, n_jobs=-1,
                ).fit(X_tv, y_tv, eval_set=[(X_vl, y_vl)], verbose=False)
                s = ic(m.predict(X_vl), y_vl)
                if not np.isnan(s) and s > best_ic:
                    best_ic, best_params = s, (depth, eta)
                    best_iters = max(50, getattr(m, "best_iteration", 200))
        depth, eta = best_params
        return xgb.XGBRegressor(
            max_depth=depth, learning_rate=eta,
            n_estimators=best_iters,
            subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample_bytree"],
            verbosity=0, random_state=self.seed, n_jobs=-1,
        ).fit(X_full, y_full)

    def _best_lgbm(self, X_tv, y_tv, X_vl, y_vl, X_full, y_full):
        cfg = self.cfg["lightgbm"]
        best_ic, best_params, best_iters = -np.inf, (31, 0.05), 200
        for leaves in cfg["num_leaves_values"]:
            for lr in cfg["learning_rate_values"]:
                m = lgb.LGBMRegressor(
                    num_leaves=leaves, learning_rate=lr,
                    n_estimators=cfg["n_estimators"],
                    verbose=-1, random_state=self.seed, n_jobs=-1,
                ).fit(
                    X_tv, y_tv,
                    eval_set=[(X_vl, y_vl)],
                    callbacks=[lgb.early_stopping(50, verbose=False),
                                lgb.log_evaluation(period=-1)],
                )
                s = ic(m.predict(X_vl), y_vl)
                if not np.isnan(s) and s > best_ic:
                    best_ic, best_params = s, (leaves, lr)
                    # best_iteration_ is -1 when early stopping never triggered
                    best_iters = max(50, m.best_iteration_) if m.best_iteration_ > 0 else 200
        leaves, lr = best_params
        final = lgb.LGBMRegressor(
            num_leaves=leaves, learning_rate=lr,
            n_estimators=best_iters,
            verbose=-1, random_state=self.seed, n_jobs=-1,
        ).fit(X_full, y_full)
        # Guard: if final model predicts constant, fall back to stable defaults
        if np.std(final.predict(X_full)) < 1e-8:
            final = lgb.LGBMRegressor(
                num_leaves=31, learning_rate=0.05, n_estimators=200,
                verbose=-1, random_state=self.seed, n_jobs=-1,
            ).fit(X_full, y_full)
        return final


# ---------------------------------------------------------------------------
# Walk-forward fold generator
# ---------------------------------------------------------------------------

def make_fold_dates(
    train_start: str = "2010-01-01",
    warmup_end_year: int = 2012,
    test_end_year: int = 2021,
) -> list:
    """Expanding-window fold definitions.

    Each fold: train = [train_start, test_year-1], test = [test_year].
    """
    folds = []
    for test_year in range(warmup_end_year + 1, test_end_year + 1):
        folds.append({
            "fold_id":    str(test_year),
            "train_start": train_start,
            "train_end":  f"{test_year - 1}-12-31",
            "test_start": f"{test_year}-01-01",
            "test_end":   f"{test_year}-12-31",
        })
    return folds
