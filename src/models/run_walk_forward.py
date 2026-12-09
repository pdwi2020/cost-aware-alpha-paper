"""Week 4: Walk-forward cross-validation over all 6 models.

Expanding window: warmup 2010-2012, step 1 year, 9 test folds (2013-2021).
Runs Track A (idiosyncratic) and Track B (raw) targets separately.
Saves fold-by-fold daily cross-sectional IC to data/processed/ic_by_fold.parquet,
the out-of-sample predictions to wf_predictions_<track>.parquet and the ensemble
weights (from earlier folds only) to ensemble_weights_by_fold.parquet.

Run:
    cd ~/ML_Paper && python3 -u src/models/run_walk_forward.py
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from src.models.model_suite import ModelSuite, make_fold_dates
from src.universe_paths import proc

FEATURES_PATH = proc(ROOT, "features_all.parquet")
OUT_PATH      = proc(ROOT, "ic_by_fold.parquet")
CONFIG_PATH   = ROOT / "configs" / "models.yaml"


def log(msg: str) -> None:
    print(msg, flush=True)


def main(with_intercept: bool = False):
    """Walk-forward CV on the primary targets (Track A is r - beta'f).
    ``with_intercept=True`` retrains Track A only, on the superseded v3 target
    r - alpha_hat - beta'f (a comparison for R1-7b), and writes
    ``ic_by_fold_with_intercept.parquet`` plus ``models_with_intercept.*``
    manifest keys."""
    log("=== Week 4: Walk-Forward Cross-Validation ===\n")
    if with_intercept:
        log("  VARIANT: Track A target with the trailing intercept (r - alpha_hat - beta'f)")
    t_start = time.time()

    # ------------------------------------------------------------------
    # 1. Load features
    # ------------------------------------------------------------------
    # Lean load: only the modelled columns, and float32 rather than float64.
    # The full 47-column float64 panel pushed this machine into ~13 GB of swap
    # on a volume with under 2 GB free, which is a hard failure rather than a
    # slow one. The models are insensitive to the dropped precision.
    import pyarrow.parquet as pq

    from src.features.feature_spec import ADDED_INTERACTIONS, KEPT_FEATURES

    log("Loading features_all.parquet (modelled columns only, float32)...")
    available = set(pq.read_schema(FEATURES_PATH).names)
    feat_cols = [c for c in list(KEPT_FEATURES) + list(ADDED_INTERACTIONS)
                 if c in available]
    target_cols = [c for c in ("target_track_a", "target_track_b") if c in available]

    # s0_eligible must come along: ModelSuite.fit_all_folds restricts training
    # and test rows to Screen 0-eligible names when the column is present, so
    # dropping it would silently widen the estimand.
    keep_cols = feat_cols + [c for c in ("s0_eligible",) if c in available]

    df = pd.read_parquet(FEATURES_PATH, columns=keep_cols + target_cols)
    df.index = df.index.set_levels(
        [df.index.levels[0], pd.to_datetime(df.index.levels[1])],
    )
    for col in df.columns:
        if df[col].dtype == "float64":
            df[col] = df[col].astype("float32")
    log(f"  Shape: {df.shape}  |  Feature cols: {len(feat_cols)}  "
        f"|  {df.memory_usage(deep=True).sum() / 1e9:.2f} GB in memory")

    if with_intercept:
        from src.features.build_target_variant import COL, OUT as TARGET_PATH
        variant = pd.read_parquet(TARGET_PATH)[COL].astype("float32")
        df["target_track_a"] = variant.reindex(df.index)
        log(f"  Variant target coverage: {df['target_track_a'].notna().mean():.3f}")

    features = df[keep_cols]

    # Per-fold checkpoints, invalidated by the panel (and, for the comparison
    # run, the alternative target file), so an interrupted run resumes by fold.
    from src.checkpoint import CHECKPOINT_ROOT, Checkpoints, stamp_of
    ckpt = Checkpoints(
        CHECKPOINT_ROOT / "walk_forward" / ("with_intercept" if with_intercept else "primary"),
        stamp_of(FEATURES_PATH, *([TARGET_PATH] if with_intercept else [])),
    )

    # ------------------------------------------------------------------
    # 2. Fold dates
    # ------------------------------------------------------------------
    fold_dates = make_fold_dates(
        train_start="2010-01-01",
        warmup_end_year=2012,
        test_end_year=2021,
    )
    log(f"  Folds: {[f['fold_id'] for f in fold_dates]}")

    # ------------------------------------------------------------------
    # 3. Run both tracks
    # ------------------------------------------------------------------
    all_results, all_weights = [], []

    tracks = [("track_b", "target_track_b"), ("track_a", "target_track_a")]
    if with_intercept:
        tracks = [t for t in tracks if t[0] == "track_a"]
    for track, target_col in tracks:
        log(f"\n{'='*60}")
        log(f"  Track: {track.upper()}  (target = {target_col})")
        log(f"{'='*60}")

        targets = df[target_col]
        log(f"  Target coverage: {targets.notna().mean():.3f}")

        suite = ModelSuite(config_path=str(CONFIG_PATH))
        t0 = time.time()
        ic_df = suite.fit_all_folds(features, targets, fold_dates,
                                    checkpoints=ckpt, unit_prefix=f"{track}_")
        elapsed = time.time() - t0

        log(f"\n  Track {track.upper()} done in {elapsed:.0f}s")
        log(f"\n  IC Summary ({track}):")
        log(ic_df.describe().round(4).to_string())
        log(f"\n  Mean IC across folds:")
        log(ic_df.mean().round(4).to_string())

        ic_df["track"] = track
        ic_df.index.name = "fold"
        all_results.append(ic_df.reset_index())

        # Out-of-sample predictions (target, six models, ensemble) for the
        # predictive-metrics stage, and the ensemble weights each fold used.
        tag = f"{track}_with_intercept" if with_intercept else track
        suite.predictions_.to_parquet(proc(ROOT, f"wf_predictions_{tag}.parquet"))
        all_weights.append(suite.ensemble_weights_.reset_index().assign(track=tag))

    # ------------------------------------------------------------------
    # 4. Save
    # ------------------------------------------------------------------
    out = pd.concat(all_results, ignore_index=True)
    out_path = OUT_PATH.with_name("ic_by_fold_with_intercept.parquet") if with_intercept else OUT_PATH
    out.to_parquet(out_path, index=False)
    log(f"\nSaved → {out_path}  ({out_path.stat().st_size / 1e3:.0f} KB)")
    w_path = out_path.with_name(out_path.name.replace("ic_by_fold", "ensemble_weights_by_fold"))
    pd.concat(all_weights, ignore_index=True).to_parquet(w_path, index=False)
    if with_intercept:
        import src.manifest as manifest
        a = out[out["track"] == "track_a"]
        for name in ("ridge", "lasso", "logistic", "rf", "xgb", "lgbm", "ensemble"):
            manifest.record(f"models_with_intercept.track_a.{name}_ic_mean",
                            float(a[name].mean()), stage="models", track="A",
                            meta={"target": "target_track_a_with_intercept", "n_folds": len(a)})
        manifest.record("models_with_intercept.track_a.ensemble_ic_std",
                        float(a["ensemble"].std()), stage="models", track="A")
    log(f"Total elapsed: {(time.time() - t_start) / 60:.1f} min")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--with-intercept-target", action="store_true",
                    help="retrain Track A on target_track_a_with_intercept, the "
                         "superseded v3 target (comparison for R1-7b)")
    main(with_intercept=ap.parse_args().with_intercept_target)
